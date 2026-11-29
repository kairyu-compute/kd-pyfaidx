from setuptools import setup
from setuptools_rust import Binding, RustExtension

rust_extensions = [
    RustExtension(
        "kaiindex._rust_core",
        path="crates/kaiindex-core/Cargo.toml",
        binding=Binding.PyO3,
        py_limited_api=True,
        features=["extension-module"],
    )
]

setup(
    rust_extensions=rust_extensions,
)
