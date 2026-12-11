# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any
import re
import json
import time
import os
import sys
import threading
import cv2  # type: ignore
import base64

import random

from openai import (  # type: ignore
    OpenAI,
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    PermissionDeniedError,
    RateLimitError,
)
from dotenv import load_dotenv  # type: ignore

from utils.common_utils import get_image_mime_type

dot_file = os.path.join(os.path.dirname(__file__), "../.env")
load_dotenv(dot_file)

_openai_client = None
_openai_client_lock = threading.Lock()

# The pipeline runs its agents in several thread pools at once (literature
# search, figures, section writing), which together open far more connections
# than a gateway typically allows. e-infra, for example, permits 4 parallel
# requests per key and rejects the rest with 429. One semaphore around every
# call caps concurrency no matter how many workers exist; surplus threads wait
# instead of failing. Raise OPENAI_MAX_PARALLEL if your endpoint allows more.
try:
    _MAX_PARALLEL = max(1, int(os.environ.get("OPENAI_MAX_PARALLEL", "3")))
except ValueError:
    _MAX_PARALLEL = 3
_REQUEST_SLOTS = threading.Semaphore(_MAX_PARALLEL)

# Capping concurrency is not the same as capping rate: when calls fail fast
# (a refused connection, a blocked key) three threads can retry hundreds of
# times a second. This enforces a floor on the gap between requests.
try:
    _MIN_REQUEST_INTERVAL = max(
        0.0, float(os.environ.get("OPENAI_MIN_REQUEST_INTERVAL_SEC", "0.25"))
    )
except ValueError:
    _MIN_REQUEST_INTERVAL = 0.25
_PACE_LOCK = threading.Lock()
_last_request_at = [0.0]

# If the endpoint keeps failing, stop asking. Sustained error traffic is what
# gets an API key blocked, and no amount of retrying fixes a dead gateway.
# Counts consecutive failures across all threads; any success resets it.
try:
    _FAILURE_LIMIT = max(1, int(os.environ.get("OPENAI_FAILURE_LIMIT", "12")))
except ValueError:
    _FAILURE_LIMIT = 12
_BREAKER_LOCK = threading.Lock()
_consecutive_failures = [0]
_breaker_reason = [""]


# GLM-5.3 cannot be run in non-thinking mode at all: the chat template dropped
# `enable_thinking` in favour of `reasoning_effort`, and passing the old flag
# silently leaves the model at its default effort of "max". Measured on the
# real outline prompt, "max" spent 9067 characters on reasoning_content before
# any answer and was still truncated; "low" spent 89 and ran to completion.
# Only models named here accept the parameter; the rest reject it with a 400.
_REASONING_EFFORT = os.environ.get("OPENAI_REASONING_EFFORT", "low").strip()
_REASONING_EFFORT_PREFIXES = tuple(
    prefix.strip()
    for prefix in os.environ.get("OPENAI_REASONING_EFFORT_MODELS", "glm-").split(",")
    if prefix.strip()
)


def _effort_for(candidate: str) -> dict:
    """The reasoning_effort kwarg for this model, or nothing if unsupported."""
    if not _REASONING_EFFORT or not candidate.startswith(_REASONING_EFFORT_PREFIXES):
        return {}
    return {"reasoning_effort": _REASONING_EFFORT}


class LLMEndpointUnavailable(RuntimeError):
    """Raised once the circuit breaker is open; retrying will not help."""


class EmptyModelResponse(RuntimeError):
    """A 200 that carried no usable content; the model did not answer."""


def _breaker_check() -> None:
    with _BREAKER_LOCK:
        if _breaker_reason[0]:
            raise LLMEndpointUnavailable(_breaker_reason[0])


def _breaker_trip(reason: str) -> None:
    with _BREAKER_LOCK:
        if not _breaker_reason[0]:
            _breaker_reason[0] = reason
            print(f"Error: halting all LLM calls. {reason}")


def _breaker_record_success() -> None:
    with _BREAKER_LOCK:
        _consecutive_failures[0] = 0


def _breaker_record_failure(error: Exception) -> None:
    with _BREAKER_LOCK:
        _consecutive_failures[0] += 1
        count = _consecutive_failures[0]
    if count >= _FAILURE_LIMIT:
        _breaker_trip(
            f"{count} consecutive failures against the endpoint "
            f"(limit OPENAI_FAILURE_LIMIT={_FAILURE_LIMIT}). Last error: {error}"
        )


def _pace_request() -> None:
    """Blocks until at least _MIN_REQUEST_INTERVAL has passed since the last."""
    if _MIN_REQUEST_INTERVAL <= 0:
        return
    with _PACE_LOCK:
        wait = _MIN_REQUEST_INTERVAL - (time.monotonic() - _last_request_at[0])
        if wait > 0:
            time.sleep(wait)
        _last_request_at[0] = time.monotonic()


# Status codes are read from the exception itself rather than matched as
# substrings: a message mentioning "4000 tokens" must not be mistaken for a
# 400, which would silently reroute the call to a different model.
_STATUS_IN_TEXT = re.compile(r"(?:error code|status(?:\s+code)?)[:\s]+(\d{3})", re.I)


def _status_code(error: Exception):
    for candidate in (
        getattr(error, "status_code", None),
        getattr(getattr(error, "response", None), "status_code", None),
    ):
        if isinstance(candidate, int):
            return candidate
    match = _STATUS_IN_TEXT.search(str(error))
    return int(match.group(1)) if match else None


def _is_rate_limit(error: Exception) -> bool:
    return isinstance(error, RateLimitError) or _status_code(error) == 429


def _is_auth_error(error: Exception) -> bool:
    """True for a rejected or blocked key: no model or retry can fix it."""
    return isinstance(
        error, (AuthenticationError, PermissionDeniedError)
    ) or _status_code(error) in (401, 403)


def _is_model_unavailable(error: Exception) -> bool:
    """True when the model group itself looks down, not merely busy."""
    if _is_rate_limit(error):
        return False
    if isinstance(error, APIConnectionError) and not isinstance(
        error, APITimeoutError
    ):
        return True
    status = _status_code(error)
    return status is not None and status >= 500


def _is_request_unsupported(error: Exception) -> bool:
    """True when the model rejects the request shape, e.g. no image support."""
    if _is_rate_limit(error):
        return False
    return _status_code(error) in (400, 404, 415, 422)


def _content_has_image(content: Any) -> bool:
    if not isinstance(content, list):
        return False
    return any(
        isinstance(part, dict) and part.get("type") == "image_url" for part in content
    )


def _env_models(env_key: str) -> list[str]:
    return [m.strip() for m in os.environ.get(env_key, "").split(",") if m.strip()]


def _model_candidates(model_name: str, needs_vision: bool) -> list[str]:
    """The requested model first, then its configured fallbacks.

    An image-bearing call is the exception: the requested model is used only
    if it is itself listed as vision-capable. Capability varies within a model
    family and cannot be guessed from the name -- measured against this
    gateway, glm-5.3-flash reads images fine while glm-5.3, glm-5 and glm all
    reject them with a 400, and gpt-oss-120b and nrp accept the request but
    see nothing and answer anyway. That last kind is why the list is a
    whitelist rather than a try-and-fall-back: a model that cannot see raises
    no error to fall back from, so unlisted models are never sent images.

    The list is a declaration, not a detection. Keep it honest: a capable
    model left out silently never gets vision work.
    """
    if not needs_vision:
        candidates = [model_name]
        for fallback in _env_models("OPENAI_FALLBACK_MODELS"):
            if fallback not in candidates:
                candidates.append(fallback)
        return candidates

    vision_models = _env_models("OPENAI_VISION_FALLBACK_MODELS")
    if not vision_models:
        # Nothing declared: the caller's model is all there is to try.
        return [model_name]

    candidates = [model_name] if model_name in vision_models else []
    if not candidates:
        print(
            f"Note: '{model_name}' is not configured as vision-capable; "
            f"sending this image request to {vision_models[0]} instead."
        )
    for fallback in vision_models:
        if fallback not in candidates:
            candidates.append(fallback)
    return candidates


def get_openai_client() -> OpenAI:
    """Returns a shared OpenAI client, creating it on first use.

    The client is created lazily so that OPENAI_API_KEY is only required when
    an OpenAI model is actually called (e.g. Gemini-only setups don't need it).
    """
    global _openai_client
    if _openai_client is None:
        with _openai_client_lock:
            if _openai_client is None:
                openai_api_key = os.environ.get("OPENAI_API_KEY")
                if not openai_api_key:
                    raise ValueError("OPENAI_API_KEY must be set to use OpenAI models.")
                # OPENAI_BASE_URL points the client at any OpenAI-compatible
                # endpoint; when unset, the official OpenAI API is used.
                # max_retries=0: the SDK retries twice by default, silently
                # tripling every attempt this module makes and hiding the real
                # request count from the logs. Retrying is handled below, where
                # it can be paced, classified and given up on.
                #
                # The SDK's own read timeout is 600 s. A model that has not
                # answered in half that is not about to, and waiting the full
                # ten minutes five times over spends an hour before the
                # fallback chain is even reached.
                try:
                    timeout_sec = float(
                        os.environ.get("OPENAI_REQUEST_TIMEOUT_SEC", "300")
                    )
                except ValueError:
                    timeout_sec = 300.0
                _openai_client = OpenAI(
                    api_key=openai_api_key,
                    base_url=os.environ.get("OPENAI_BASE_URL") or None,
                    max_retries=0,
                    timeout=timeout_sec,
                )
    return _openai_client


def resolve_model_name(model_name: str) -> str:
    """Maps Gemini model names to OPENAI_DEFAULT_MODEL.

    All models are served through the OpenAI-compatible client, but several
    defaults and internal calls still name Gemini models. When
    OPENAI_DEFAULT_MODEL is set, those names are replaced by it.
    """
    default_model = os.environ.get("OPENAI_DEFAULT_MODEL")
    if default_model and model_name.lower().startswith("gemini"):
        return default_model
    return model_name


def parse_openai_json_results(response: str):
    if not response or not isinstance(response, str):
        return None

    json_pattern = r"```json(.*?)```"
    matches = re.findall(json_pattern, response, re.DOTALL)

    if not matches:
        json_pattern = r"(\{.*\}|\[.*\])"
        matches = re.findall(json_pattern, response, re.DOTALL)

    for json_string in matches:
        json_string = json_string.strip()
        try:
            parsed_json = json.loads(json_string)
            return parsed_json
        except json.JSONDecodeError:
            try:
                json_string_clean = re.sub(r"[\x00-\x1F\x7F]", "", json_string)
                json_string_clean = re.sub(r",\s*([\]}])", r"\1", json_string_clean)
                json_string_clean = re.sub(
                    r'\\(?![\\"/bfnrtu])', r"\\\\", json_string_clean
                )

                parsed_json = json.loads(json_string_clean)
                return parsed_json
            except json.JSONDecodeError:
                continue

    try:
        start_idx = response.find("{")
        end_idx = response.rfind("}")
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            json_string = response[start_idx : end_idx + 1]
            json_string_clean = re.sub(r"[\x00-\x1F\x7F]", "", json_string)
            json_string_clean = re.sub(r",\s*([\]}])", r"\1", json_string_clean)
            json_string_clean = re.sub(
                r'\\(?![\\"/bfnrtu])', r"\\\\", json_string_clean
            )
            return json.loads(json_string_clean)
    except Exception:
        pass

    try:
        start_idx = response.find("[")
        end_idx = response.rfind("]")
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            json_string = response[start_idx : end_idx + 1]
            json_string_clean = re.sub(r"[\x00-\x1F\x7F]", "", json_string)
            json_string_clean = re.sub(r",\s*([\]}])", r"\1", json_string_clean)
            json_string_clean = re.sub(
                r'\\(?![\\"/bfnrtu])', r"\\\\", json_string_clean
            )
            return json.loads(json_string_clean)
    except Exception:
        pass

    return None  # No valid JSON found


def call_openai_models_with_content(
    content: list[Any],
    model_name: str,
    max_retries: int = 5,
    base_interval_sec: int = 5,
    result_parsing_func: callable = parse_openai_json_results,
    generation_configs: dict = {},
    check_parsed_response_not_none: bool = True,
    system_prompt: str = None,
):
    raw_response = None
    parsed_response = None
    openai_client = get_openai_client()
    model_name = resolve_model_name(model_name)
    candidates = _model_candidates(model_name, _content_has_image(content))
    last_error = None

    _breaker_check()

    for model_idx, candidate in enumerate(candidates):
        if model_idx:
            print(
                f"Note: falling back to model '{candidate}' after "
                f"'{candidates[model_idx - 1]}' could not serve the request."
            )

        timeouts = 0
        empties = 0

        for attempt in range(max_retries):
            try:
                messages = []
                if system_prompt:
                    role = (
                        "developer" if candidate.startswith(("o1", "o3")) else "system"
                    )
                    messages.append({"role": role, "content": system_prompt})

                messages.append({"role": "user", "content": content})

                configs = {**_effort_for(candidate), **generation_configs}

                with _REQUEST_SLOTS:
                    _breaker_check()
                    _pace_request()
                    try:
                        response = openai_client.chat.completions.create(
                            model=candidate,
                            messages=messages,
                            **configs,
                        )
                    except Exception as exc:
                        # A model that does not know the parameter rejects the
                        # whole request. Drop it and try once more rather than
                        # burning the candidate over a tuning knob.
                        if "reasoning_effort" not in configs or not _is_request_unsupported(exc):
                            raise
                        print(
                            f"Note: '{candidate}' rejected reasoning_effort; "
                            f"retrying without it."
                        )
                        configs.pop("reasoning_effort")
                        response = openai_client.chat.completions.create(
                            model=candidate,
                            messages=messages,
                            **configs,
                        )
                _breaker_record_success()
                message = response.choices[0].message
                raw_response = message.content

                # Reasoning models on this gateway put their chain of thought in
                # `reasoning_content` and leave `content` null until they are
                # finished thinking. If the token budget runs out first the call
                # returns 200 with no answer in it. That is a failed generation,
                # not an empty one: treat it like any other model failure so the
                # retry and fallback machinery gets a chance to handle it.
                if not (raw_response or "").strip():
                    reasoning = getattr(message, "reasoning_content", None) or ""
                    raise EmptyModelResponse(
                        f"'{candidate}' returned no content "
                        f"(finish_reason={response.choices[0].finish_reason}, "
                        f"reasoning_content={len(reasoning)} chars)."
                    )

                parsed_response = result_parsing_func(raw_response)

                if check_parsed_response_not_none:
                    assert (
                        parsed_response is not None
                    ), f"Parsed response is None, Here is the raw response:\n{raw_response}"

                return {
                    "raw_response": raw_response,
                    "parsed_response": parsed_response,
                }

            except LLMEndpointUnavailable:
                raise

            except Exception as e:
                last_error = e
                print(
                    f"Warning: OpenAI API call (model={candidate}) failed on attempt {attempt + 1} of {max_retries}. Error: {e}",
                )

                # A rejected or blocked key fails identically for every model,
                # every retry and every thread. Trip the breaker so the whole
                # run stops instead of each worker rediscovering it.
                if _is_auth_error(e):
                    _breaker_trip(f"The API key was rejected: {e}")
                    raise e

                _breaker_record_failure(e)
                _breaker_check()

                # A model group that is down, or that rejects the request shape
                # outright, will not recover by being asked again: switch to the
                # next candidate rather than spending the remaining attempts.
                if (_is_model_unavailable(e) or _is_request_unsupported(e)) and (
                    model_idx + 1 < len(candidates)
                ):
                    break

                # One timeout is bad luck; two in a row means this model cannot
                # answer this prompt in the time allowed, and a third attempt
                # only spends the timeout again. Hand the work to the next
                # candidate, which may simply be faster.
                # An empty completion is a sampling fluke, not a dead model:
                # the same request usually succeeds on the next attempt. Only
                # a model that keeps answering with nothing is worth leaving.
                if isinstance(e, EmptyModelResponse):
                    empties += 1
                    if empties >= 2 and model_idx + 1 < len(candidates):
                        print(
                            f"Note: '{candidate}' returned no content "
                            f"{empties} times; trying the next model instead."
                        )
                        break

                if isinstance(e, APITimeoutError):
                    timeouts += 1
                    if timeouts >= 2 and model_idx + 1 < len(candidates):
                        print(
                            f"Note: '{candidate}' timed out {timeouts} times; "
                            "trying the next model instead."
                        )
                        break

                if attempt + 1 == max_retries:
                    print(
                        f"Error: All {max_retries} retry attempts failed for model '{candidate}'."
                    )
                    break

                # Exponential from the first retry onwards: a retry with no
                # delay just adds to the pressure that caused the failure.
                delay = base_interval_sec * (2**attempt)
                if _is_rate_limit(e):
                    delay = max(delay, base_interval_sec * (attempt + 1))
                # Jitter, so that threads failing together do not retry in
                # lockstep and rebuild the same burst.
                delay = random.uniform(delay * 0.5, delay)
                print(f"Retrying in {delay:.1f} seconds...")
                time.sleep(delay)

    print(f"Error: every candidate model failed ({', '.join(candidates)}).")
    raise last_error


def call_openai_models_with_text_prompt(
    prompt: str,
    model_name: str,
    result_parsing_func: callable = parse_openai_json_results,
    generation_configs: dict = {},
    check_parsed_response_not_none: bool = True,
    max_retries: int = 5,
    base_interval_sec: int = 5,
    system_prompt: str = None,
):
    return call_openai_models_with_content(
        content=[{"type": "text", "text": prompt}],
        model_name=model_name,
        result_parsing_func=result_parsing_func,
        generation_configs=generation_configs,
        check_parsed_response_not_none=check_parsed_response_not_none,
        max_retries=max_retries,
        base_interval_sec=base_interval_sec,
        system_prompt=system_prompt,
    )


def get_openai_image_part_from_path(image_path: str):
    with open(image_path, "rb") as image_file:
        base64_image = base64.b64encode(image_file.read()).decode("utf-8")

    mime_type = get_image_mime_type(image_path, default="image/jpeg")
    image_content = [
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:{mime_type};base64,{base64_image}",
            },
        }
    ]
    return image_content
