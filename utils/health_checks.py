#!/usr/bin/env python3
"""
Health Check Utilities for RL Researcher Arena

Provides health check functions for all external service dependencies:
- OpenRouter (LLM API Gateway)
- W&B (Weights & Biases for experiment tracking)
- Modal (Serverless GPU platform)

These checks are used by the /api/health endpoint to monitor service availability.

Pattern: Service Health Check Pattern
Documentation: REFLECTION_03_INTEGRATION_PATTERNS.md
"""

import requests
import os
from typing import Dict, Any
from datetime import datetime


def check_openrouter_health() -> Dict[str, Any]:
    """
    Check OpenRouter API health and availability.

    Tests connectivity to the OpenRouter API by fetching the models list.
    This is a lightweight check that verifies:
    - API is reachable
    - API key is valid
    - Service is responding

    Returns:
        dict: Health status with structure:
            {
                "status": "healthy" | "degraded" | "down",
                "latency_ms": float (response time in milliseconds),
                "error": str | None (error message if failed)
            }

    Examples:
        >>> check_openrouter_health()
        {'status': 'healthy', 'latency_ms': 234.5, 'error': None}

        >>> # When service is down:
        >>> check_openrouter_health()
        {'status': 'down', 'latency_ms': None, 'error': 'Connection timeout'}
    """
    try:
        api_key = os.getenv("OPEN_ROUTER_API_KEY")
        if not api_key:
            return {
                "status": "down",
                "latency_ms": None,
                "error": "OPEN_ROUTER_API_KEY not set"
            }

        # Make lightweight health check request
        response = requests.get(
            "https://openrouter.ai/api/v1/models",
            headers={
                "Authorization": f"Bearer {api_key}",
                "HTTP-Referer": "https://github.com/your-repo/mlops_mcp",
            },
            timeout=5  # 5 second timeout
        )

        latency_ms = response.elapsed.total_seconds() * 1000

        if response.status_code == 200:
            return {
                "status": "healthy",
                "latency_ms": round(latency_ms, 2),
                "error": None
            }
        elif response.status_code == 401:
            return {
                "status": "down",
                "latency_ms": round(latency_ms, 2),
                "error": "Invalid API key"
            }
        else:
            return {
                "status": "degraded",
                "latency_ms": round(latency_ms, 2),
                "error": f"HTTP {response.status_code}: {response.text[:100]}"
            }

    except requests.exceptions.Timeout:
        return {
            "status": "down",
            "latency_ms": None,
            "error": "Connection timeout (>5s)"
        }
    except requests.exceptions.ConnectionError:
        return {
            "status": "down",
            "latency_ms": None,
            "error": "Connection refused - service unreachable"
        }
    except Exception as e:
        return {
            "status": "down",
            "latency_ms": None,
            "error": f"Unexpected error: {str(e)}"
        }


def check_wandb_health() -> Dict[str, Any]:
    """
    Check Weights & Biases (W&B) API health and authentication.

    Tests W&B availability by attempting to authenticate with the API key.
    This verifies:
    - API key is set
    - API key is valid
    - W&B service is reachable

    Returns:
        dict: Health status with structure:
            {
                "status": "healthy" | "down",
                "error": str | None (error message if failed)
            }

    Examples:
        >>> check_wandb_health()
        {'status': 'healthy', 'error': None}

        >>> # When API key is invalid:
        >>> check_wandb_health()
        {'status': 'down', 'error': 'Invalid API key'}

    Notes:
        - Does NOT create a W&B run (lightweight check only)
        - Uses wandb.login() which validates the key
        - Safe to call frequently for monitoring
    """
    try:
        api_key = os.getenv("WANDB_API_KEY")
        if not api_key:
            return {
                "status": "down",
                "error": "WANDB_API_KEY not set"
            }

        # Try to authenticate with W&B
        # Note: This doesn't import wandb at module level to avoid
        # import-time failures on Modal functions
        import wandb

        # Verify API key is valid by attempting login
        # relogin=True forces re-authentication
        wandb.login(key=api_key, relogin=True, force=True)

        return {
            "status": "healthy",
            "error": None
        }

    except Exception as e:
        error_str = str(e)

        if "Invalid API key" in error_str or "401" in error_str:
            return {
                "status": "down",
                "error": "Invalid API key"
            }
        elif "timeout" in error_str.lower():
            return {
                "status": "down",
                "error": "Connection timeout"
            }
        else:
            return {
                "status": "down",
                "error": f"W&B unavailable: {error_str[:100]}"
            }


def check_modal_health() -> Dict[str, Any]:
    """
    Check Modal platform health and authentication.

    Tests Modal availability by verifying:
    - Modal SDK is installed
    - Modal credentials are configured
    - Can import Modal without errors

    Returns:
        dict: Health status with structure:
            {
                "status": "healthy" | "down",
                "error": str | None (error message if failed),
                "version": str | None (Modal SDK version)
            }

    Examples:
        >>> check_modal_health()
        {'status': 'healthy', 'error': None, 'version': '0.57.0'}

        >>> # When Modal not configured:
        >>> check_modal_health()
        {'status': 'down', 'error': 'Modal credentials not configured', 'version': None}

    Notes:
        - Lightweight check (doesn't spawn containers)
        - Verifies SDK installation and credentials
        - Does NOT test actual function execution (too expensive)
    """
    try:
        # Try to import modal
        import modal

        # Check if credentials are configured
        # Modal stores credentials in ~/.modal.toml
        token_id = os.getenv("MODAL_TOKEN_ID")
        token_secret = os.getenv("MODAL_TOKEN_SECRET")

        if not token_id or not token_secret:
            # Check if credentials file exists
            import pathlib
            config_path = pathlib.Path.home() / ".modal.toml"

            if not config_path.exists():
                return {
                    "status": "down",
                    "error": "Modal credentials not configured (missing .modal.toml)",
                    "version": None
                }

        # If we got here, Modal is importable and has credentials
        version = getattr(modal, "__version__", "unknown")

        return {
            "status": "healthy",
            "error": None,
            "version": version
        }

    except ImportError:
        return {
            "status": "down",
            "error": "Modal SDK not installed (pip install modal)",
            "version": None
        }
    except Exception as e:
        return {
            "status": "down",
            "error": f"Modal check failed: {str(e)[:100]}",
            "version": None
        }


def check_all_services() -> Dict[str, Any]:
    """
    Check health of all external services.

    Runs health checks for OpenRouter, W&B, and Modal in parallel.
    Determines overall system health based on individual service statuses.

    Returns:
        dict: Overall health status with structure:
            {
                "status": "healthy" | "degraded" | "down",
                "timestamp": str (ISO 8601 timestamp),
                "services": {
                    "openrouter": dict,  # Result from check_openrouter_health()
                    "wandb": dict,       # Result from check_wandb_health()
                    "modal": dict        # Result from check_modal_health()
                }
            }

    Status Logic:
        - "healthy": All services are healthy
        - "degraded": One or more services down, but system still functional
        - "down": Critical services down, system cannot function

    Critical Services:
        - OpenRouter: Critical (needed for code generation)
        - W&B: Non-critical (can train without it)
        - Modal: Critical (needed for training)

    Examples:
        >>> check_all_services()
        {
            "status": "healthy",
            "timestamp": "2025-10-27T10:30:00Z",
            "services": {
                "openrouter": {"status": "healthy", ...},
                "wandb": {"status": "healthy", ...},
                "modal": {"status": "healthy", ...}
            }
        }

    Notes:
        - Safe to call frequently (all checks are lightweight)
        - Results cached for 30s (can be added in future optimization)
        - Used by /api/health endpoint
    """
    # Run all health checks
    openrouter = check_openrouter_health()
    wandb_health = check_wandb_health()
    modal = check_modal_health()

    # Determine overall status
    # Critical services: OpenRouter (for generation), Modal (for training)
    # Non-critical: W&B (nice to have, but can train without it)

    critical_services = [openrouter, modal]
    all_services = [openrouter, wandb_health, modal]

    # Check if all critical services are healthy
    all_critical_healthy = all(
        s["status"] == "healthy"
        for s in critical_services
    )

    # Check if all services are healthy
    all_services_healthy = all(
        s["status"] == "healthy"
        for s in all_services
    )

    if all_services_healthy:
        overall_status = "healthy"
    elif all_critical_healthy:
        overall_status = "degraded"  # W&B down but system functional
    else:
        overall_status = "down"  # Critical service down

    return {
        "status": overall_status,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "services": {
            "openrouter": openrouter,
            "wandb": wandb_health,
            "modal": modal
        }
    }


# =============================================================================
# Testing & Development
# =============================================================================

if __name__ == "__main__":
    """
    Test health checks locally.

    Usage:
        python utils/health_checks.py

    This will check all services and print results.
    """
    print("=" * 60)
    print("RL Researcher Arena - Health Check")
    print("=" * 60)
    print()

    result = check_all_services()

    print(f"Overall Status: {result['status'].upper()}")
    print(f"Timestamp: {result['timestamp']}")
    print()

    for service_name, service_status in result['services'].items():
        print(f"{service_name.upper()}:")
        for key, value in service_status.items():
            print(f"  {key}: {value}")
        print()

    # Exit with appropriate code
    if result['status'] == "healthy":
        exit(0)
    elif result['status'] == "degraded":
        exit(1)
    else:  # down
        exit(2)
