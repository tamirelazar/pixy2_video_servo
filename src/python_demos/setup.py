from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
import os

class CustomBuildExtCommand(build_ext):
    """Custom build command to ensure SWIG wrapper is properly generated"""
    def build_extension(self, ext):
        self._ctypes = isinstance(ext, Extension)
        return build_ext.build_extension(self, ext)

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
    'pixy.i',  # SWIG interface file must be first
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
    arduino_inc,
    libusb_inc,
    os.path.join(root_dir, 'src'),
    '.',  # For SWIG-generated files
]

# Define the extension module
pixy_module = Extension('_pixy',
                       sources=sources,
                       include_dirs=include_dirs,
                       library_dirs=['/usr/local/lib'],
                       libraries=['usb-1.0'],
                       extra_compile_args=['-g', '-O0', '-fPIC', '-DDEBUG'],
                       swig_opts=['-c++', '-py3', '-modern', '-builtin'],  # Updated SWIG options
                       language='c++')

# Setup configuration
setup(
    name='pixy',
    version='1.0',
    description='Python wrapper for Pixy2 USB library',
    author='Charmed Labs',
    ext_modules=[pixy_module],
    py_modules=['pixy'],
    cmdclass={
        'build_ext': CustomBuildExtCommand,
    },
    setup_requires=['setuptools>=18.0', 'wheel'],
    install_requires=['setuptools>=18.0'],
) 