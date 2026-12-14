"""Shared FA4 setup for the Molab training and experiment notebooks."""

def install_fa4():
    from pathlib import Path
    import importlib
    import subprocess
    import sys

    repo = Path("/tmp/flash-attn-4-sm120")
    libs = Path("/tmp/py-libs")
    cache = Path("/tmp/pip-cache")

    libs.mkdir(exist_ok=True)
    cache.mkdir(exist_ok=True)

    # Install FA4 dependencies for every prepared session; pip reuses its cache.
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install",
            "--cache-dir", str(cache), "--target", str(libs),
            "kernels", "nvidia-cutlass-dsl", "einops", "apache-tvm-ffi",
        ],
        check=True,
    )

    # 2. Restore the source if /tmp was cleared.
    if not repo.exists():
        subprocess.run(
            [
                "git", "clone",
                "https://huggingface.co/SecondNatureComputing/flash-attn-4-sm120",
                str(repo),
            ],
            check=True,
        )

    # 3. Apply all source patches BEFORE importing FA4.
    build = repo / "build/torch-cuda"

    def patch_file(path, replacements):
        source = path.read_text()
        updated = source

        for old, new in replacements:
            if old in updated:
                updated = updated.replace(old, new)
            elif new not in updated:
                raise RuntimeError(
                    f"Unexpected source in {path.name}: {old!r}"
                )

        if updated != source:
            backup = path.with_suffix(".py.bak")
            if not backup.exists():
                backup.write_text(source)
            path.write_text(updated)


    # A. Existing CUTLASS atomic API compatibility fix.
    patch_file(
        build / "utils.py",
        [
            (
                "res=T.f32(), op=nvvm.AtomicOpKind.FADD",
                "op=nvvm.AtomicOpKind.FADD",
            ),
        ],
    )


    # B. Explicit int32 seed types at forward/backward entry points.
    for filename in ["flash_fwd.py", "flash_bwd.py"]:
        patch_file(
            build / filename,
            [
                (
                    "dropout_seed_lo: Optional[int] = None",
                    "dropout_seed_lo: Optional[Int32] = None",
                ),
                (
                    "dropout_seed_hi: Optional[int] = None",
                    "dropout_seed_hi: Optional[Int32] = None",
                ),
            ],
        )


    # C. Signed seed-word conversion and safe automatic seed generation.
    interface_path = build / "interface.py"
    source = interface_path.read_text()

    helper = (
        "\ndef _seed_word_i32(value):\n"
        "    # Preserve the 32-bit pattern using a signed int32 representation.\n"
        "    return (int(value) + 2**31) % 2**32 - 2**31\n"
    )

    if "def _seed_word_i32(" not in source:
        backup = interface_path.with_suffix(".py.bak")
        if not backup.exists():
            backup.write_text(source)
        interface_path.write_text(source + "\n" + helper)

    patch_file(
        interface_path,
        [
            (
                "int(dropout_seed & 0xFFFFFFFF)",
                "_seed_word_i32(dropout_seed & 0xFFFFFFFF)",
            ),
            (
                "int((dropout_seed >> 32) & 0xFFFFFFFF)",
                "_seed_word_i32((dropout_seed >> 32) & 0xFFFFFFFF)",
            ),
            (
                "torch.randint(0, 2**63, (1,), dtype=torch.int64)",
                "torch.randint(0, 2**63 - 1, (1,), dtype=torch.int64)",
            ),
        ],
    )

    source = interface_path.read_text()

    # Only modify compile-time argument lists.
    # Leave runtime argument lists unchanged.
    markers = [
        "compile_args = [",
        "_flash_attn_bwd.compile_cache[compile_key] = cute.compile(",
    ]

    expressions = [
        "_seed_word_i32(dropout_seed & 0xFFFFFFFF)",
        "_seed_word_i32((dropout_seed >> 32) & 0xFFFFFFFF)",
    ]

    for marker in markers:
        if source.count(marker) != 1:
            raise RuntimeError(f"Unexpected FA4 source layout: {marker}")

        start = source.index(marker)
        end = source.index("current_stream,", start)
        section = source[start:end]

        for expression in expressions:
            replacement = f"Int32({expression})"

            # Safe to rerun.
            if replacement in section:
                continue

            if section.count(expression) != 1:
                raise RuntimeError(
                    f"Expected one compile-time occurrence: {expression}"
                )

            section = section.replace(expression, replacement)

        source = source[:start] + section + source[end:]

    interface_path.write_text(source)
    print("FA4 compile-time seed arguments patched")

    # print("FA4 source patches applied")

    # 4. Make dependencies and patched FA4 importable.
    sys.path.insert(0, str(libs))
    sys.path.insert(0, str(repo / "build"))
    importlib.invalidate_caches()

    fa4 = importlib.import_module("torch-cuda")
    print("Loaded:", fa4.__file__)
    return fa4


def install_liger():
    """Install liger-kernel with --no-deps so PyTorch's pinned Triton is preserved."""
    from pathlib import Path
    import importlib
    import shutil
    import subprocess
    import sys

    try:
        return importlib.import_module("liger_kernel")
    except ImportError:
        pass

    libs = Path("/tmp/py-libs")
    cache = Path("/tmp/pip-cache")
    libs.mkdir(exist_ok=True)
    cache.mkdir(exist_ok=True)

    if str(libs) not in sys.path:
        sys.path.insert(0, str(libs))
    importlib.invalidate_caches()
    try:
        return importlib.import_module("liger_kernel")
    except ImportError:
        pass

    # Install with --no-deps so liger-kernel does not upgrade Triton past PyTorch's version.
    uv = shutil.which("uv")
    if uv is not None:
        cmd = [
            uv, "pip", "install", "--no-deps",
            "--python", sys.executable, "--target", str(libs),
            "liger-kernel",
        ]
    else:
        cmd = [
            sys.executable, "-m", "pip", "install", "--no-deps",
            "--cache-dir", str(cache), "--target", str(libs),
            "liger-kernel",
        ]
    subprocess.run(cmd, check=True)
    importlib.invalidate_caches()
    liger = importlib.import_module("liger_kernel")
    from . import utils as _utils
    _utils._LIGER_CE_CACHE = None
    print("Loaded liger_kernel (--no-deps):", liger.__file__)
    return liger
