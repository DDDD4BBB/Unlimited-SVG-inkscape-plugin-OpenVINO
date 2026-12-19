use std::path::PathBuf;

fn main() {
    let sdk = std::env::var_os("UNLIMITED_SVG_OPENVINO")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("../ov/.venv/Lib/site-packages/openvino"));
    let sdk = std::path::absolute(sdk).expect("OpenVINO SDK directory");
    let libs = sdk.join("libs");
    println!("cargo:rerun-if-env-changed=UNLIMITED_SVG_OPENVINO");
    println!("cargo:rerun-if-changed=src/native.cpp");
    println!("cargo:rustc-link-search=native={}", libs.display());
    println!("cargo:rustc-link-lib=dylib=openvino");
    println!("cargo:rustc-link-lib=dylib=dxgi");
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .flag("/Zc:__cplusplus")
        .flag("/EHsc")
        .define("NOMINMAX", None)
        .include(sdk.join("include"))
        .file("src/native.cpp")
        .compile("unlimited_svg_native");
}
