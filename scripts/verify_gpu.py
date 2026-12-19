"""Verify CUDA tensor operators on the RTX 5090 in the Isaac Lab environment."""

import torch


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    capability = torch.cuda.get_device_capability(0)
    if capability != (12, 0):
        raise RuntimeError(f"Expected RTX 5090 sm_120, got sm_{capability[0]}{capability[1]}")
    device = torch.device("cuda")
    lhs = torch.randn((256, 256), device=device)
    rhs = torch.randn((256, 256), device=device)
    product = lhs @ rhs
    jacobian = torch.randn((2, 6, 7), device=device)
    task = torch.randn((2, 6, 1), device=device)
    solution = torch.linalg.lstsq(jacobian, task).solution
    torch.cuda.synchronize()
    if not torch.isfinite(product).all() or not torch.isfinite(solution).all():
        raise RuntimeError("CUDA tensor result contains non-finite values")
    print(f"CUDA tensor verification OK: torch={torch.__version__}, cuda={torch.version.cuda}, device={torch.cuda.get_device_name(0)}, capability=sm_{capability[0]}{capability[1]}")


if __name__ == "__main__":
    main()
