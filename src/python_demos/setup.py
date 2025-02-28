from distutils.core import setup, Extension
import os

# Get the absolute path to the source directories
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(current_dir))
libpixyusb2_src = os.path.join(root_dir, 'src', 'libpixyusb2', 'src')
libpixyusb2_inc = os.path.join(root_dir, 'src', 'libpixyusb2', 'include')
common_inc = os.path.join(root_dir, 'src', 'common', 'inc')
common_src = os.path.join(root_dir, 'src', 'common', 'src')
arduino_inc = os.path.join(root_dir, 'src', 'arduino', 'libraries', 'Pixy2')
libusb_inc = '/usr/local/include/libusb-1.0'  # Homebrew installs headers here

# Source files
sources = [
    'pixy_python_interface.cpp',
    os.path.join(libpixyusb2_src, 'libpixyusb2.cpp'),
    os.path.join(libpixyusb2_src, 'usblink.cpp'),
    os.path.join(libpixyusb2_src, 'util.cpp'),
    os.path.join(common_src, 'chirp.cpp')
]

# Include directories
include_dirs = [
    libpixyusb2_inc,
    common_inc,
    arduino_inc,  # Add Arduino libraries directory
    libusb_inc,
    os.path.join(root_dir, 'src')  # Add this to help with relative includes
]

# Library directories
library_dirs = ['/usr/local/lib']

# Define the extension module
pixy_module = Extension('_pixy',
                       sources=sources,
                       include_dirs=include_dirs,
                       library_dirs=library_dirs,
                       libraries=['usb-1.0'],
                       extra_compile_args=['-g', '-O0', '-fPIC', '-DDEBUG'],  # Added DEBUG flag
                       language='c++')

# Setup configuration
setup(name='pixy',
      version='1.0',
      description='Python wrapper for Pixy2 USB library',
      ext_modules=[pixy_module],
      py_modules=['pixy']) 