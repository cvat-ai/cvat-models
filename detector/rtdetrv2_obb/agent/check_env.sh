#!/bin/bash

# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

validate_access_token() {
    if [ -z "$CVAT_ACCESS_TOKEN" ]; then
        echo "Error: CVAT_ACCESS_TOKEN environment variable must be set."
        exit 1
    fi
}

resolve_base_url() {
    if [ -z "$CVAT_BASE_URL" ]; then
        echo "Warning: CVAT_BASE_URL environment variable is missing, using https://app.cvat.ai as default."
        CVAT_BASE_URL="https://app.cvat.ai"
    fi
}

resolve_org_slug() {
    ORG_SLUG_ARGS=()
    if [ -z "$ORG_SLUG" ]; then
        ORG_CURL_ARGS=(--data-urlencode "org=")
    else
        echo "Using organization: $ORG_SLUG"
        ORG_SLUG_ARGS=(--organization "$ORG_SLUG")
        ORG_CURL_ARGS=(--data-urlencode "org=$ORG_SLUG")
    fi
}

resolve_cuda() {
    if [ "$USE_CUDA" = "true" ]; then
        echo "Using CUDA! Please ensure that you are using proper image with CUDA support"
        USE_CUDA_ARGS=(-p device=str:cuda)
    else
        echo "Using CPU."
    fi
}

resolve_model_params() {
    if ! [[ "$MODEL_CONFIG_PARAMS" =~ (^|.*[[:space:]])-p[[:space:]]+checkpoint_group=str:(dota_1_ss|dota_1_ms|diorr)($|[[:space:]]) ]]; then
        echo "Error: MODEL_CONFIG_PARAMS must set checkpoint_group to dota_1_ss, dota_1_ms, or diorr."
        exit 1
    fi
    CHECKPOINT_GROUP="${BASH_REMATCH[2]}"
}

resolve_function_name() {
    if [ -z "$FUNCTION_NAME" ]; then
        echo "Error: FUNCTION_NAME environment variable must be set."
        exit 1
    else
        echo "Using FUNCTION_NAME: $FUNCTION_NAME"
    fi
}

resolve_visibility() {
    if [ -z "$FUNCTION_VISIBILITY" ]; then
        echo "Warning: FUNCTION_VISIBILITY environment variable not found. Default is private"
        VISIBILITY_ARGS=(--visibility private)
        echo "This function will be visible to you and ORG members if ORG_SLUG is set, but not to other users of this CVAT instance."
    else
        if [ "$FUNCTION_VISIBILITY" = "public" ]; then
            echo "This function will be visible to all users of this CVAT instance."
            VISIBILITY_ARGS=(--visibility "$FUNCTION_VISIBILITY")
        else
            echo "FUNCTION_VISIBILITY must be private or public. Defaulting to private visibility."
            echo "This function will be visible to you and ORG members if ORG_SLUG is set, but not to other users of this CVAT instance."
            VISIBILITY_ARGS=(--visibility private)
        fi
    fi
}

common_env() {
    validate_access_token
    resolve_base_url
    resolve_org_slug
}
