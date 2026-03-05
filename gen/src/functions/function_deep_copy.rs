use super::function_trait::FunctionBridgeGenerator;
use crate::config::ConfigTypeDimLayout;
use proc_macro2::{Delimiter, Group, TokenStream};
use quote::{ToTokens, TokenStreamExt, format_ident, quote};

/// Code generator for the `Kokkos::deep_copy` bridge function.
pub struct DeepCopyConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> DeepCopyConfig<'a> {
    /// Creates a new `DeepCopyConfig` from the given view configuration.
    pub fn new(config: &'a ConfigTypeDimLayout) -> Self {
        DeepCopyConfig { config }
    }
}

impl<'a> FunctionBridgeGenerator for DeepCopyConfig<'a> {
    fn get_func_decls_config(&self) -> impl ToTokens {
        DeepCopyDeclsConfig {
            config: self.config,
        }
    }

    fn get_func_matchs_config(&self) -> impl ToTokens {
        DeepCopyMatchConfig {
            config: self.config,
        }
    }

    fn get_func_cpp_config(&self) -> impl ToString {
        DeepCopyCPPConfig {
            config: self.config,
        }
    }
}

/// Sub-config of `DeepCopyConfig`
///
/// Generates match arms for the user accessible `deep_copy` function, over all ViewHolder variants and memory spaces.
pub struct DeepCopyMatchConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for DeepCopyMatchConfig<'a> {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        let host_view_holder_extension_ident = &self.config.get_host_view_holder_ext_ident();
        let device_view_holder_extension_ident = &self.config.get_device_view_holder_ext_ident();

        let raw_extension = self.config.get_raw_extension();

        let fn_deep_copy_hth_ident = format_ident!("deep_copy_hth_{}", raw_extension);
        let fn_deep_copy_htd_ident = format_ident!("deep_copy_htd_{}", raw_extension);
        let fn_deep_copy_dth_ident = format_ident!("deep_copy_dth_{}", raw_extension);
        let fn_deep_copy_dtd_ident = format_ident!("deep_copy_dtd_{}", raw_extension);

        tokens.append(Group::new(
            Delimiter::None,
            quote! {
                ViewHolder::#host_view_holder_extension_ident(v1) => {
                    match &src.view_holder {
                        ViewHolder::#host_view_holder_extension_ident(v2) => unsafe {
                            #fn_deep_copy_hth_ident(v1.clone(), v2.clone());
                        },
                        ViewHolder::#device_view_holder_extension_ident(v2) => unsafe {
                            #fn_deep_copy_dth_ident(v1.clone(), v2.clone());
                        },
                        _ => unreachable!()
                    }
                },
                ViewHolder::#device_view_holder_extension_ident(v1) => {
                    match &src.view_holder {
                        ViewHolder::#device_view_holder_extension_ident(v2) => unsafe {
                            #fn_deep_copy_dtd_ident(v1.clone(), v2.clone());
                        },
                        ViewHolder::#host_view_holder_extension_ident(v2) => unsafe {
                            #fn_deep_copy_htd_ident(v1.clone(), v2.clone());
                        },
                        _ => unreachable!()
                    }
                }
            },
        ));
    }
}

/// Sub-config of `DeepCopyConfig`
///
/// Generates CXX bridge declarations for the four `deep_copy` variants, with strongly typed identifiers (e.g hth: host to host, dth: device to host, ...).
pub struct DeepCopyDeclsConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for DeepCopyDeclsConfig<'a> {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        let host_view_holder_ident = &self.config.get_host_view_holder_ident();
        let device_view_holder_ident = &self.config.get_device_view_holder_ident();

        let raw_extension = self.config.get_raw_extension();

        let fn_deep_copy_hth_ident = format_ident!("deep_copy_hth_{}", raw_extension);
        let fn_deep_copy_htd_ident = format_ident!("deep_copy_htd_{}", raw_extension);
        let fn_deep_copy_dth_ident = format_ident!("deep_copy_dth_{}", raw_extension);
        let fn_deep_copy_dtd_ident = format_ident!("deep_copy_dtd_{}", raw_extension);

        tokens.append(Group::new(Delimiter::None, quote! {
            #[allow(dead_code)]
            unsafe fn #fn_deep_copy_hth_ident(dest: SharedPtr<#host_view_holder_ident>, src: SharedPtr<#host_view_holder_ident>);
            #[allow(dead_code)]
            unsafe fn #fn_deep_copy_htd_ident(dest: SharedPtr<#device_view_holder_ident>, src: SharedPtr<#host_view_holder_ident>);
            #[allow(dead_code)]
            unsafe fn #fn_deep_copy_dth_ident(dest: SharedPtr<#host_view_holder_ident>, src: SharedPtr<#device_view_holder_ident>);
            #[allow(dead_code)]
            unsafe fn #fn_deep_copy_dtd_ident(dest: SharedPtr<#device_view_holder_ident>, src: SharedPtr<#device_view_holder_ident>);
        }));
    }
}

/// Sub-config of `DeepCopyConfig`
///
/// Generates the C++ implementations for the `deep_copy` bridge functions.
pub struct DeepCopyCPPConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

#[allow(clippy::to_string_trait_impl)]
impl<'a> ToString for DeepCopyCPPConfig<'a> {
    fn to_string(&self) -> String {
        let raw_extension = &self.config.get_raw_extension();
        let host_extension = &self.config.get_host_extension();
        let device_extension = &self.config.get_device_extension();

        format!(
"
void deep_copy_hth_{raw_extension}(std::shared_ptr<ViewHolder_{host_extension}> dest, std::shared_ptr<ViewHolder_{host_extension}> src) {{
    Kokkos::deep_copy(dest->get_view(), src->get_view());
}}

void deep_copy_dth_{raw_extension}(std::shared_ptr<ViewHolder_{host_extension}> dest, std::shared_ptr<ViewHolder_{device_extension}> src) {{
    Kokkos::deep_copy(dest->get_view(), src->get_view());
}}

void deep_copy_htd_{raw_extension}(std::shared_ptr<ViewHolder_{device_extension}> dest, std::shared_ptr<ViewHolder_{host_extension}> src) {{
    Kokkos::deep_copy(dest->get_view(), src->get_view());
}}

void deep_copy_dtd_{raw_extension}(std::shared_ptr<ViewHolder_{device_extension}> dest, std::shared_ptr<ViewHolder_{device_extension}> src) {{
    Kokkos::deep_copy(dest->get_view(), src->get_view());
}}"
        )
    }
}
