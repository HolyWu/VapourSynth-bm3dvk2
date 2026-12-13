project('bm3dvk2', 'cpp',
    default_options: ['buildtype=release', 'b_lto=true', 'b_ndebug=if-release', 'cpp_std=c++20'],
    license: 'GPL-3.0-or-later',
    license_files: 'LICENSE',
    meson_version: '>=1.6.0',
    version: '4.0',
)

py = import('python').find_installation(pure: false)

version = meson.project_version().split('.')

vulkan_dep = dependency('vulkan', required: false, version: '>=1.4.304')
if not (vulkan_dep.found() and meson.get_compiler('cpp').has_header('vulkan/vulkan_core.h', dependencies: vulkan_dep))
    vulkan_dep = subproject('vulkan-headers').get_variable('vulkan_headers_dep')
endif

add_project_arguments(
    '-DBM3DVK_VERSION_MAJOR=@0@'.format(version[0].to_int()),
    '-DBM3DVK_VERSION_MINOR=@0@'.format(version.get(1, '0').to_int()),
    '-D_CRT_SECURE_NO_WARNINGS',
    '-DVS_USE_API_43',
    '-fno-math-errno',
    '-fno-trapping-math',
    '-I' + run_command(py, '-c', 'import vapoursynth as vs; print(vs.get_include())', check: true).stdout().strip(),
    language: 'cpp',
)

shared_module('bm3dvk2',
    files('src/bm3dvk.cpp'),
    dependencies: vulkan_dep.partial_dependency(compile_args: true, includes: true),
    gnu_symbol_visibility: 'hidden',
    install: true,
    install_dir: py.get_install_dir() / 'vapoursynth/plugins',
    name_prefix: '',
)
