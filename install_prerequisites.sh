#!/bin/bash

# Function to detect OS
detect_os() {
    if [[ "$OSTYPE" == "darwin"* ]]; then
        echo "macos"
    elif [[ -f /etc/os-release ]]; then
        source /etc/os-release
        echo "$ID"
    else
        echo "unknown"
    fi
}

# Function to check if a command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Get OS type
OS=$(detect_os)
echo "Detected OS: $OS"

# Install prerequisites based on OS
case $OS in
    "macos")
        # Check if Homebrew is installed
        if ! command_exists brew; then
            echo "Homebrew not found. Installing Homebrew..."
            /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
        fi

        # Install dependencies using Homebrew
        echo "Installing dependencies using Homebrew..."
        brew install swig libusb portaudio ffmpeg
        ;;
    
    "ubuntu"|"debian")
        # Update package list
        echo "Updating package list..."
        sudo apt-get update

        # Install dependencies
        echo "Installing dependencies..."
        sudo apt-get install -y swig libusb-1.0-0-dev python3-dev portaudio19-dev ffmpeg
        ;;
    
    *)
        echo "Unsupported operating system: $OS"
        echo "Please install the following packages manually:"
        echo "- SWIG"
        echo "- libusb-1.0"
        echo "- Python development headers"
        echo "- PortAudio"
        echo "- FFmpeg"
        exit 1
        ;;
esac

# Verify installations
echo -e "\nVerifying installations..."

# Check SWIG
if command_exists swig; then
    echo "✓ SWIG installed successfully"
    swig -version | head -n 1
else
    echo "✗ SWIG installation failed"
fi

# Check libusb
if pkg-config --exists libusb-1.0; then
    echo "✓ libusb-1.0 installed successfully"
    pkg-config --modversion libusb-1.0
else
    echo "✗ libusb-1.0 installation failed or pkg-config not found"
fi

# Check Python development headers
if [ "$OS" = "ubuntu" ] || [ "$OS" = "debian" ]; then
    if dpkg -l | grep -q "python3-dev"; then
        echo "✓ Python development headers installed successfully"
    else
        echo "✗ Python development headers installation failed"
    fi
fi

# Check PortAudio
if [ "$OS" = "macos" ] && pkg-config --exists portaudio-2.0; then
    echo "✓ PortAudio installed successfully"
    pkg-config --modversion portaudio-2.0
elif [ "$OS" = "ubuntu" ] || [ "$OS" = "debian" ]; then
    if dpkg -l | grep -q "portaudio19-dev"; then
        echo "✓ PortAudio installed successfully"
    else
        echo "✗ PortAudio installation failed"
    fi
else
    echo "✗ PortAudio installation could not be verified"
fi

# Check FFmpeg
if command_exists ffmpeg; then
    echo "✓ FFmpeg installed successfully"
    ffmpeg -version | head -n 1
else
    echo "✗ FFmpeg installation failed or ffmpeg not found"
fi

echo -e "\nPrerequisites installation completed!" 