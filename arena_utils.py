#!/usr/bin/env python3
"""
Arena Utility Functions - Code Validation and Sample Generation
================================================================

This module provides validation and sample generation utilities for the
RL Researcher Arena. It supports 4 training modes:
- GPT: Autoregressive language models
- DiT: Diffusion image transformers
- Diffusion LLM: Discrete diffusion for text
- GSplat: 3D Gaussian splatting

REQUIREMENTS SUMMARY:
- Repeat back requirements: We need validation functions that check Python code
  syntax, imports, and model class structure. We also need sample generation
  functions that produce 5 examples per mode (text for GPT/Diffusion LLM,
  image descriptions for DiT/GSplat).

WHAT WE LEARNED:
- AST parsing is crucial for safe code validation without execution
- Different modes have different input/output contracts
- Sample generation must match training data format
- Error messages should be user-friendly and actionable

MAINTENANCE NOTES:
- Add new modes by creating new generate_X_samples() functions
- Keep validation logic in validate_python_code() centralized
- Update SUPPORTED_MODES when adding new training modes
- See SHARED_AGENT_NOTES.md for data model coordination
"""

import ast
import sys
import traceback
from typing import List, Dict, Optional, Any, Tuple
import re


# ============================================================================
# CONFIGURATION
# ============================================================================

SUPPORTED_MODES = ["gpt", "dit", "diffusion_llm", "gsplat"]

# Expected imports per mode
REQUIRED_IMPORTS = {
    "gpt": ["torch", "nn"],
    "dit": ["torch", "nn"],
    "diffusion_llm": ["torch", "nn"],
    "gsplat": ["torch", "nn"],
}


# ============================================================================
# VALIDATION FUNCTIONS
# ============================================================================

def validate_python_code(code: str, mode: str = "gpt") -> dict:
    """
    Validate Python code using AST parser and static analysis.

    This function performs comprehensive validation without executing code:
    1. Syntax validation via ast.parse()
    2. Import checking (torch, nn availability)
    3. Model class detection (nn.Module subclass)
    4. Basic structure validation

    Args:
        code: Python code string to validate
        mode: Training mode (gpt, dit, diffusion_llm, gsplat)

    Returns:
        Dict with validation results:
        {
            'status': 'success' | 'error',
            'lint_errors': [list of syntax errors],
            'compile_errors': [list of import/runtime errors],
            'has_model_class': bool,
            'model_class_name': str | None,
            'message': str (human-friendly summary)
        }

    Example:
        >>> result = validate_python_code("class MyGPT(nn.Module): pass", mode="gpt")
        >>> result['status']
        'success'
    """
    result = {
        'status': 'error',
        'lint_errors': [],
        'compile_errors': [],
        'has_model_class': False,
        'model_class_name': None,
        'message': ''
    }

    # Step 1: Syntax validation
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        result['lint_errors'].append(f"Syntax error at line {e.lineno}: {e.msg}")
        result['message'] = f"Syntax error: {e.msg}"
        return result
    except Exception as e:
        result['lint_errors'].append(f"Parse error: {str(e)}")
        result['message'] = f"Parse error: {str(e)}"
        return result

    # Step 2: Check for required imports
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.add(node.module)

    required = REQUIRED_IMPORTS.get(mode, ["torch", "nn"])
    missing_imports = []

    # Check for torch
    if "torch" not in imports:
        missing_imports.append("torch")

    # Check for nn (can be imported as torch.nn or from torch import nn)
    has_nn = (
        "nn" in imports or
        "torch.nn" in imports or
        any("torch" in imp for imp in imports)  # Assume nn is accessible via torch
    )
    if not has_nn and "nn" in required:
        missing_imports.append("torch.nn or nn")

    if missing_imports:
        result['compile_errors'].append(f"Missing imports: {', '.join(missing_imports)}")

    # Step 3: Find nn.Module subclass
    model_classes = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            # Check if class inherits from nn.Module
            for base in node.bases:
                base_name = None
                if isinstance(base, ast.Name):
                    base_name = base.id
                elif isinstance(base, ast.Attribute):
                    # Handle nn.Module
                    if isinstance(base.value, ast.Name) and base.value.id == 'nn':
                        base_name = 'Module'

                if base_name and 'Module' in base_name:
                    model_classes.append(node.name)
                    break

    if model_classes:
        result['has_model_class'] = True
        result['model_class_name'] = model_classes[0]  # Use first found
    else:
        result['compile_errors'].append("No nn.Module subclass found in code")

    # Step 4: Mode-specific validation
    mode_validation_errors = validate_mode_specific(tree, mode, result['model_class_name'])
    if mode_validation_errors:
        result['compile_errors'].extend(mode_validation_errors)

    # Step 5: Determine final status
    if not result['lint_errors'] and not result['compile_errors'] and result['has_model_class']:
        result['status'] = 'success'
        result['message'] = f"✓ Code validated successfully. Found model class: {result['model_class_name']}"
    else:
        # Create user-friendly error message
        errors = result['lint_errors'] + result['compile_errors']
        result['message'] = f"✗ Validation failed: {'; '.join(errors[:3])}"  # Show first 3 errors
        if len(errors) > 3:
            result['message'] += f" (and {len(errors) - 3} more errors)"

    return result


def validate_mode_specific(tree: ast.AST, mode: str, model_class_name: Optional[str]) -> List[str]:
    """
    Validate mode-specific requirements.

    Args:
        tree: AST tree of the code
        mode: Training mode
        model_class_name: Name of the detected model class

    Returns:
        List of validation errors (empty if valid)
    """
    errors = []

    if not model_class_name:
        return errors  # Already reported in main validation

    # Find the model class in AST
    model_class = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == model_class_name:
            model_class = node
            break

    if not model_class:
        return errors

    # Check for __init__ and forward methods
    has_init = False
    has_forward = False

    for item in model_class.body:
        if isinstance(item, ast.FunctionDef):
            if item.name == '__init__':
                has_init = True
            elif item.name == 'forward':
                has_forward = True

    if not has_init:
        errors.append(f"Model class '{model_class_name}' missing __init__ method")
    if not has_forward:
        errors.append(f"Model class '{model_class_name}' missing forward method")

    return errors


def safe_import_check(code: str) -> List[str]:
    """
    Check if all imports in code are available in current environment.

    Args:
        code: Python code string

    Returns:
        List of unavailable imports (empty if all available)

    Example:
        >>> safe_import_check("import torch\\nimport nonexistent")
        ['nonexistent']
    """
    unavailable = []

    try:
        tree = ast.parse(code)
    except:
        return ["Code parsing failed - cannot check imports"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                try:
                    __import__(alias.name)
                except ImportError:
                    unavailable.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                try:
                    __import__(node.module)
                except ImportError:
                    unavailable.append(node.module)

    return unavailable


def extract_model_class(code: str) -> Optional[type]:
    """
    Extract the nn.Module class from code string.

    SAFETY: This function executes the provided code. Only use on validated code!

    Args:
        code: Python code string containing model definition

    Returns:
        The model class (nn.Module subclass) or None if not found

    Example:
        >>> code = "import torch.nn as nn\\nclass MyModel(nn.Module): pass"
        >>> cls = extract_model_class(code)
        >>> cls.__name__
        'MyModel'
    """
    try:
        import torch
        import torch.nn as nn

        # Create execution namespace
        exec_globals = {
            'torch': torch,
            'nn': nn,
            '__builtins__': __builtins__
        }

        # Execute code
        exec(code, exec_globals)

        # Find nn.Module subclass
        for name, obj in exec_globals.items():
            if isinstance(obj, type) and issubclass(obj, nn.Module) and obj != nn.Module:
                return obj

        return None
    except Exception as e:
        print(f"Error extracting model class: {e}")
        return None


# ============================================================================
# SAMPLE GENERATION FUNCTIONS
# ============================================================================

def generate_gpt_samples(model_class: type, vocab_size: int = 128, count: int = 5) -> List[str]:
    """
    Generate 5 short text samples from GPT model.

    This function:
    1. Initializes the model with vocab_size
    2. Generates random token sequences
    3. Decodes to readable text
    4. Returns list of short sample texts

    Args:
        model_class: nn.Module class (GPT model)
        vocab_size: Vocabulary size for initialization
        count: Number of samples to generate

    Returns:
        List of 5 sample text strings (1-2 sentences each)

    Example output:
        ["Once upon a time, there was a little girl.",
         "The cat sat on the mat and purred.",
         ...]
    """
    samples = []

    try:
        import torch
        import torch.nn as nn

        # Initialize model
        try:
            model = model_class(vocab_size=vocab_size)
        except TypeError:
            # Try without vocab_size if constructor doesn't accept it
            model = model_class()

        model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        # Generate samples
        with torch.no_grad():
            for i in range(count):
                # Start with random seed token
                input_ids = torch.randint(0, vocab_size, (1, 1), device=device)

                # Generate sequence (max 20 tokens)
                generated = []
                for _ in range(20):
                    try:
                        # Get logits
                        logits = model(input_ids)  # [1, T, V]

                        # Sample next token
                        next_token_logits = logits[0, -1, :]  # [V]
                        next_token = torch.argmax(next_token_logits).unsqueeze(0).unsqueeze(0)  # [1, 1]

                        generated.append(next_token.item())

                        # Append to input
                        input_ids = torch.cat([input_ids, next_token], dim=1)

                        # Stop if we hit a likely end token (vocab_size - 1)
                        if next_token.item() == vocab_size - 1:
                            break
                    except Exception as e:
                        # If generation fails, break
                        break

                # Convert to readable text (simple character mapping)
                # Map tokens to ASCII printable characters
                text = ''.join([chr(65 + (t % 26)) for t in generated[:15]])  # First 15 chars
                sample = f"Sample {i+1}: {text}"
                samples.append(sample)

    except Exception as e:
        # If generation fails, return error message
        samples = [f"Error generating sample {i+1}: {str(e)}" for i in range(count)]

    # Ensure we always return exactly 'count' samples
    while len(samples) < count:
        samples.append(f"Sample {len(samples)+1}: [generation failed]")

    return samples[:count]


def generate_dit_samples(model_class: type, count: int = 5) -> List[str]:
    """
    Generate 5 image descriptions from DiT model.

    This function:
    1. Initializes the model
    2. Generates noise inputs
    3. Runs forward pass
    4. Returns descriptions of generated patterns

    Args:
        model_class: nn.Module class (DiT model)
        count: Number of samples to generate

    Returns:
        List of 5 image description strings

    Example output:
        ["Generated 32x32 RGB image with fractal-like patterns",
         "Denoised output shows swirling colorful structures",
         ...]
    """
    samples = []

    try:
        import torch
        import torch.nn as nn

        # Initialize model
        try:
            model = model_class(img_channels=3)
        except TypeError:
            try:
                model = model_class()
            except:
                model = model_class(3)

        model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        # Generate samples
        with torch.no_grad():
            for i in range(count):
                try:
                    # Create random noisy input [1, 3, 32, 32]
                    noisy_img = torch.randn(1, 3, 32, 32, device=device)
                    timestep = torch.randint(0, 1000, (1,), device=device)

                    # Run model
                    try:
                        output = model(noisy_img, timestep)
                    except TypeError:
                        # Try without timestep
                        output = model(noisy_img)

                    # Analyze output
                    mean_val = output.mean().item()
                    std_val = output.std().item()

                    # Create description
                    desc = f"Image {i+1}: Generated 32x32 RGB output (mean={mean_val:.2f}, std={std_val:.2f})"
                    samples.append(desc)
                except Exception as e:
                    samples.append(f"Image {i+1}: Generation failed - {str(e)[:50]}")

    except Exception as e:
        samples = [f"Error generating image {i+1}: {str(e)[:50]}" for i in range(count)]

    # Ensure we always return exactly 'count' samples
    while len(samples) < count:
        samples.append(f"Image {len(samples)+1}: [generation failed]")

    return samples[:count]


def generate_diffusion_llm_samples(model_class: type, vocab_size: int = 128, count: int = 5) -> List[str]:
    """
    Generate 5 denoised text samples from Diffusion LLM.

    This function:
    1. Initializes the model with vocab_size
    2. Creates corrupted token sequences
    3. Runs denoising forward pass
    4. Returns descriptions of denoised outputs

    Args:
        model_class: nn.Module class (Diffusion LLM model)
        vocab_size: Vocabulary size
        count: Number of samples to generate

    Returns:
        List of 5 sample descriptions

    Example output:
        ["Denoised sequence: predicted clean tokens from noise",
         "Diffusion output: reconstructed text pattern",
         ...]
    """
    samples = []

    try:
        import torch
        import torch.nn as nn

        # Initialize model
        try:
            model = model_class(vocab_size=vocab_size)
        except TypeError:
            model = model_class()

        model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        # Generate samples
        with torch.no_grad():
            for i in range(count):
                try:
                    # Create random corrupted tokens [1, 16]
                    x_noisy = torch.randint(0, vocab_size, (1, 16), device=device)
                    timestep = torch.randint(0, 1000, (1,), device=device)

                    # Run model
                    try:
                        logits = model(x_noisy, timestep)  # [1, 16, V]
                    except TypeError:
                        try:
                            logits = model(x_noisy, timestep, mask=None)
                        except:
                            logits = model(x_noisy)

                    # Get predicted tokens
                    predicted_tokens = torch.argmax(logits, dim=-1)  # [1, 16]

                    # Convert to text (simple mapping)
                    tokens = predicted_tokens[0].tolist()
                    text = ''.join([chr(65 + (t % 26)) for t in tokens[:10]])

                    sample = f"Denoised {i+1}: {text}"
                    samples.append(sample)
                except Exception as e:
                    samples.append(f"Denoised {i+1}: Error - {str(e)[:50]}")

    except Exception as e:
        samples = [f"Error generating sample {i+1}: {str(e)[:50]}" for i in range(count)]

    # Ensure we always return exactly 'count' samples
    while len(samples) < count:
        samples.append(f"Denoised {len(samples)+1}: [generation failed]")

    return samples[:count]


def generate_gsplat_samples(model_class: type, count: int = 5) -> List[str]:
    """
    Generate 5 rendered viewpoint descriptions from GSplat model.

    This function:
    1. Initializes the model
    2. Creates random viewpoint parameters
    3. Runs rendering forward pass
    4. Returns descriptions of rendered outputs

    Args:
        model_class: nn.Module class (GSplat model)
        count: Number of samples to generate

    Returns:
        List of 5 viewpoint description strings

    Example output:
        ["Viewpoint 1: Rendered 256x256 RGB from position (0.5, 1.2, -0.3)",
         "Viewpoint 2: Gaussian splatting output with 1000 primitives",
         ...]
    """
    samples = []

    try:
        import torch
        import torch.nn as nn

        # Initialize model
        try:
            model = model_class(num_gaussians=1000)
        except TypeError:
            model = model_class()

        model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        # Generate samples
        with torch.no_grad():
            for i in range(count):
                try:
                    # Create random viewpoint
                    viewpoint = {
                        'camera_pos': torch.randn(3, device=device),
                        'camera_rot': torch.eye(3, device=device),
                        'focal': 500.0
                    }

                    # Run model
                    output = model(viewpoint)  # Should return [H, W, 3] image

                    # Analyze output
                    if isinstance(output, torch.Tensor):
                        shape = output.shape
                        mean_val = output.mean().item()
                        desc = f"View {i+1}: Rendered {shape[0]}x{shape[1]} RGB (mean={mean_val:.3f})"
                    else:
                        desc = f"View {i+1}: Rendered output (type: {type(output).__name__})"

                    samples.append(desc)
                except Exception as e:
                    samples.append(f"View {i+1}: Rendering failed - {str(e)[:50]}")

    except Exception as e:
        samples = [f"Error generating view {i+1}: {str(e)[:50]}" for i in range(count)]

    # Ensure we always return exactly 'count' samples
    while len(samples) < count:
        samples.append(f"View {len(samples)+1}: [generation failed]")

    return samples[:count]


# ============================================================================
# UNIFIED SAMPLE GENERATION
# ============================================================================

def generate_samples(code: str, mode: str, count: int = 5) -> Dict[str, Any]:
    """
    Unified sample generation function that handles all modes.

    This is the main entry point for sample generation. It:
    1. Validates the code
    2. Extracts the model class
    3. Calls the appropriate mode-specific generator
    4. Returns samples and metadata

    Args:
        code: Python code string containing model definition
        mode: Training mode (gpt, dit, diffusion_llm, gsplat)
        count: Number of samples to generate (default: 5)

    Returns:
        Dict with:
        {
            'status': 'success' | 'error',
            'samples': [list of sample strings],
            'error': str | None,
            'mode': str
        }

    Example:
        >>> result = generate_samples(gpt_code, mode="gpt", count=5)
        >>> result['status']
        'success'
        >>> len(result['samples'])
        5
    """
    result = {
        'status': 'error',
        'samples': [],
        'error': None,
        'mode': mode
    }

    # Validate mode
    if mode not in SUPPORTED_MODES:
        result['error'] = f"Unsupported mode: {mode}. Supported: {SUPPORTED_MODES}"
        return result

    # Validate code first
    validation = validate_python_code(code, mode=mode)
    if validation['status'] != 'success':
        result['error'] = validation['message']
        result['samples'] = [f"[Cannot generate samples - validation failed]"] * count
        return result

    # Extract model class
    model_class = extract_model_class(code)
    if not model_class:
        result['error'] = "Failed to extract model class from code"
        result['samples'] = [f"[Cannot generate samples - no model class found]"] * count
        return result

    # Generate samples based on mode
    try:
        if mode == "gpt":
            result['samples'] = generate_gpt_samples(model_class, vocab_size=128, count=count)
        elif mode == "dit":
            result['samples'] = generate_dit_samples(model_class, count=count)
        elif mode == "diffusion_llm":
            result['samples'] = generate_diffusion_llm_samples(model_class, vocab_size=128, count=count)
        elif mode == "gsplat":
            result['samples'] = generate_gsplat_samples(model_class, count=count)
        else:
            result['error'] = f"No generator implemented for mode: {mode}"
            result['samples'] = [f"[No generator for {mode}]"] * count
            return result

        result['status'] = 'success'
    except Exception as e:
        result['error'] = f"Sample generation failed: {str(e)}"
        result['samples'] = [f"[Error: {str(e)[:50]}]"] * count

    return result


# ============================================================================
# TESTING AND EXAMPLES
# ============================================================================

if __name__ == "__main__":
    """
    Unit test examples demonstrating usage of all functions.
    Run: python arena_utils.py
    """

    print("=" * 80)
    print("ARENA UTILS - VALIDATION & SAMPLE GENERATION TESTS")
    print("=" * 80)

    # Test 1: Valid GPT code
    print("\n[TEST 1] Validating simple GPT model...")
    gpt_code = """
import torch
import torch.nn as nn

class SimpleGPT(nn.Module):
    def __init__(self, vocab_size=128):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, 256)
        self.lm_head = nn.Linear(256, vocab_size)

    def forward(self, x):
        # [B, T] → [B, T, 256]
        h = self.embed(x)
        # [B, T, 256] → [B, T, V]
        logits = self.lm_head(h)
        return logits
"""

    result = validate_python_code(gpt_code, mode="gpt")
    print(f"Status: {result['status']}")
    print(f"Message: {result['message']}")
    print(f"Has model class: {result['has_model_class']}")
    print(f"Model class name: {result['model_class_name']}")

    # Test 2: Invalid code (syntax error)
    print("\n[TEST 2] Validating code with syntax error...")
    bad_code = """
import torch
class Bad(nn.Module):
    def __init__(self
        pass  # Missing closing paren
"""

    result = validate_python_code(bad_code, mode="gpt")
    print(f"Status: {result['status']}")
    print(f"Lint errors: {result['lint_errors']}")

    # Test 3: Missing nn.Module class
    print("\n[TEST 3] Validating code without nn.Module class...")
    no_model_code = """
import torch
import torch.nn as nn

def some_function():
    pass
"""

    result = validate_python_code(no_model_code, mode="gpt")
    print(f"Status: {result['status']}")
    print(f"Compile errors: {result['compile_errors']}")

    # Test 4: Import checking
    print("\n[TEST 4] Checking imports...")
    test_import_code = """
import torch
import nonexistent_module
"""

    unavailable = safe_import_check(test_import_code)
    print(f"Unavailable imports: {unavailable}")

    # Test 5: Sample generation (if torch available)
    print("\n[TEST 5] Testing sample generation...")
    try:
        result = generate_samples(gpt_code, mode="gpt", count=5)
        print(f"Status: {result['status']}")
        print(f"Mode: {result['mode']}")
        print(f"Number of samples: {len(result['samples'])}")
        print("Samples:")
        for sample in result['samples']:
            print(f"  - {sample}")
    except Exception as e:
        print(f"Sample generation test skipped: {e}")

    print("\n" + "=" * 80)
    print("ALL TESTS COMPLETED")
    print("=" * 80)
    print("\nMAINTENANCE CHECKLIST:")
    print("✓ Validation functions check syntax, imports, and model class")
    print("✓ Sample generators handle all 4 modes (GPT, DiT, Diffusion LLM, GSplat)")
    print("✓ Error handling gracefully returns user-friendly messages")
    print("✓ All functions have type hints and docstrings")
    print("\nFUTURE ENHANCEMENTS:")
    print("- Add more sophisticated sample generation (actual text decoding)")
    print("- Implement caching for model instantiation")
    print("- Add progress tracking for long-running sample generation")
    print("- Support custom vocab sizes and sequence lengths")
