use super::function_trait::FunctionBridgeGenerator;
use crate::config::ConfigTypeDimLayout;
use proc_macro2::{Delimiter, Group, TokenStream};
use quote::{ToTokens, TokenStreamExt, format_ident, quote};

/// Code generator for the `Kokkos::create_mirror` bridge function.
pub struct CreateMirrorConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> CreateMirrorConfig<'a> {
    /// Creates a new `CreateMirrorConfig` from the given view configuration.
    pub fn new(config: &'a ConfigTypeDimLayout) -> Self {
        CreateMirrorConfig { config }
    }
}

impl<'a> FunctionBridgeGenerator for CreateMirrorConfig<'a> {
    fn get_func_decls_config(&self) -> impl ToTokens {
        CreateMirrorDeclsConfig {
            config: self.config,
        }
    }

    fn get_func_matchs_config(&self) -> impl ToTokens {
        CreateMirrorMatchConfig {
            config: self.config,
        }
    }

    fn get_func_cpp_config(&self) -> impl ToString {
        CreateMirrorCPPConfig {
            config: self.config,
        }
    }
}

/// Sub-config of `CreateMirrorConfig`
///
/// Generates match arms for the user accessible `create_mirror` function, over all ViewHolder variants and memory spaces.
pub struct CreateMirrorMatchConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for CreateMirrorMatchConfig<'a> {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        let host_view_holder_extension_ident = &self.config.get_host_view_holder_ext_ident();
        let device_view_holder_extension_ident = &self.config.get_device_view_holder_ext_ident();

        let raw_extension = self.config.get_raw_extension();

        let fn_create_mirror_hth_ident = format_ident!("create_mirror_hth_{}", raw_extension);
        let fn_create_mirror_htd_ident = format_ident!("create_mirror_htd_{}", raw_extension);
        let fn_create_mirror_dth_ident = format_ident!("create_mirror_dth_{}", raw_extension);
        let fn_create_mirror_dtd_ident = format_ident!("create_mirror_dtd_{}", raw_extension);

        tokens.append(Group::new(
            Delimiter::None,
            quote! {
                ViewHolder::#host_view_holder_extension_ident(v) => {
                    match mem_space {
                        MemSpace::HostSpace => unsafe {
                            ViewHolder::#host_view_holder_extension_ident(#fn_create_mirror_hth_ident(v.clone()))
                        },
                        MemSpace::DeviceSpace => unsafe {
                            ViewHolder::#device_view_holder_extension_ident(#fn_create_mirror_htd_ident(v.clone()))
                        },
                    }
                },
                ViewHolder::#device_view_holder_extension_ident(v) => {
                    match mem_space {
                        MemSpace::HostSpace => unsafe {
                            ViewHolder::#host_view_holder_extension_ident(#fn_create_mirror_dth_ident(v.clone()))
                        },
                        MemSpace::DeviceSpace => unsafe {
                            ViewHolder::#device_view_holder_extension_ident(#fn_create_mirror_dtd_ident(v.clone()))
                        },
                    }
                }
            }
        ));
    }
}

/// Sub-config of `CreateMirrorConfig`
///
/// Generates CXX bridge declarations for the four `create_mirror` variants, with strongly typed identifiers (e.g hth: host to host, dth: device to host, ...).
pub struct CreateMirrorDeclsConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for CreateMirrorDeclsConfig<'a> {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        let host_view_holder_ident = &self.config.get_host_view_holder_ident();
        let device_view_holder_ident = &self.config.get_device_view_holder_ident();

        let raw_extension = self.config.get_raw_extension();

        let fn_create_mirror_hth_ident = format_ident!("create_mirror_hth_{}", raw_extension);
        let fn_create_mirror_htd_ident = format_ident!("create_mirror_htd_{}", raw_extension);
        let fn_create_mirror_dth_ident = format_ident!("create_mirror_dth_{}", raw_extension);
        let fn_create_mirror_dtd_ident = format_ident!("create_mirror_dtd_{}", raw_extension);

        tokens.append(Group::new(Delimiter::None, quote! {
            #[allow(dead_code)]
            unsafe fn #fn_create_mirror_hth_ident(src: SharedPtr<#host_view_holder_ident>) -> SharedPtr<#host_view_holder_ident>;
            #[allow(dead_code)]
            unsafe fn #fn_create_mirror_dth_ident(src: SharedPtr<#device_view_holder_ident>) -> SharedPtr<#host_view_holder_ident>;
            #[allow(dead_code)]
            unsafe fn #fn_create_mirror_htd_ident(src: SharedPtr<#host_view_holder_ident>) -> SharedPtr<#device_view_holder_ident>;
            #[allow(dead_code)]
            unsafe fn #fn_create_mirror_dtd_ident(src: SharedPtr<#device_view_holder_ident>) -> SharedPtr<#device_view_holder_ident>;
        }));
    }
}

/// Sub-config of `CreateMirrorConfig`
///
/// Generates the C++ implementations for the `create_mirror` bridge functions.
pub struct CreateMirrorCPPConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

#[allow(clippy::to_string_trait_impl)]
impl<'a> ToString for CreateMirrorCPPConfig<'a> {
    fn to_string(&self) -> String {
        let raw_extension = &self.config.get_raw_extension();
        let host_extension = &self.config.get_host_extension();
        let device_extension = &self.config.get_device_extension();

        format!(
"
std::shared_ptr<ViewHolder_{host_extension}> create_mirror_hth_{raw_extension}(std::shared_ptr<ViewHolder_{host_extension}> src) {{
    auto mirror_view = Kokkos::create_mirror(Kokkos::HostSpace(), src->get_view());
    return std::shared_ptr<ViewHolder_{host_extension}>(new ViewHolder_{host_extension}(mirror_view));
}}

std::shared_ptr<ViewHolder_{host_extension}> create_mirror_dth_{raw_extension}(std::shared_ptr<ViewHolder_{device_extension}> src) {{
    auto mirror_view = Kokkos::create_mirror(Kokkos::HostSpace(), src->get_view());
    return std::shared_ptr<ViewHolder_{host_extension}>(new ViewHolder_{host_extension}(mirror_view));
}}

std::shared_ptr<ViewHolder_{device_extension}> create_mirror_htd_{raw_extension}(std::shared_ptr<ViewHolder_{host_extension}> src) {{
    auto mirror_view = Kokkos::create_mirror(Kokkos::DefaultExecutionSpace::memory_space(), src->get_view());
    return std::shared_ptr<ViewHolder_{device_extension}>(new ViewHolder_{device_extension}(mirror_view));
}}

std::shared_ptr<ViewHolder_{device_extension}> create_mirror_dtd_{raw_extension}(std::shared_ptr<ViewHolder_{device_extension}> src) {{
    auto mirror_view = Kokkos::create_mirror(Kokkos::DefaultExecutionSpace::memory_space(), src->get_view());
    return std::shared_ptr<ViewHolder_{device_extension}>(new ViewHolder_{device_extension}(mirror_view));
}}"
        )
    }
}
