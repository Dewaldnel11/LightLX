// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "LightLXWorkbench",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "LightLXWorkbenchCore", targets: ["LightLXWorkbenchCore"]),
        .executable(name: "LightLXWorkbenchApp", targets: ["LightLXWorkbenchApp"]),
    ],
    targets: [
        .target(name: "LightLXWorkbenchCore"),
        .executableTarget(name: "LightLXWorkbenchApp", dependencies: ["LightLXWorkbenchCore"]),
        .testTarget(name: "LightLXWorkbenchCoreTests", dependencies: ["LightLXWorkbenchCore"]),
    ]
)
