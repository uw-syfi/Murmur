// swift-tools-version:5.10
import PackageDescription

let package = Package(
    name: "MurmurApp",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(name: "MurmurApp", path: "Sources/MurmurApp")
    ]
)
