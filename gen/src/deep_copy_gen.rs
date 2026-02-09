use crate::config::Config;
use crate::parser::{Dimension, Layout, ViewDataType};
use proc_macro2::{Delimiter, Group, TokenStream};
use quote::{ToTokens, TokenStreamExt, format_ident, quote};

// Core structure that holds the different parts of deep_copy's implementation generator.
// Each of the sub-config implement either ToTokens (match_config & decls_config) or ToString (cpp_config).
pub struct DeepCopyConfig {
    pub match_config: DeepCopyMatchConfig,
    pub decls_config: DeepCopyDeclsConfig,
    pub cpp_config: DeepCopyCPPConfig,
}

impl DeepCopyConfig {
    pub fn new(data_type: ViewDataType, dimension: Dimension, layout: Layout) -> Self {
        let config = Config::new(data_type, dimension, layout);

        DeepCopyConfig {
            match_config: DeepCopyMatchConfig { config },
            decls_config: DeepCopyDeclsConfig { config },
            cpp_config: DeepCopyCPPConfig { config },
        }
    }
}

// Sub-config of deep_copy's config structure, handling the generation of the enum's match inside the generated, user accessible, function 'deep_copy'.
pub struct DeepCopyMatchConfig {
    config: Config,
}

impl ToTokens for DeepCopyMatchConfig {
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
                    match src.view_holder {
                        ViewHolder::#host_view_holder_extension_ident(v2) => unsafe {
                            #fn_deep_copy_hth_ident(v1 as *mut _, v2 as *const _);
                        },
                        ViewHolder::#device_view_holder_extension_ident(v2) => unsafe {
                            #fn_deep_copy_dth_ident(v1 as *mut _, v2 as *const _);
                        },
                        _ => unreachable!()
                    }
                },
                ViewHolder::#device_view_holder_extension_ident(v1) => {
                    match src.view_holder {
                        ViewHolder::#device_view_holder_extension_ident(v2) => unsafe {
                            #fn_deep_copy_dtd_ident(v1 as *mut _, v2 as *const _);
                        },
                        ViewHolder::#host_view_holder_extension_ident(v2) => unsafe {
                            #fn_deep_copy_htd_ident(v1 as *mut _, v2 as *const _);
                        },
                        _ => unreachable!()
                    }
                }
            },
        ));
    }
}

// Sub-config of deep_copy's config structure, handling the generation of the declarations of the deep_copy functions accross the bridge, with a strongly typed identifier.
pub struct DeepCopyDeclsConfig {
    config: Config,
}

impl ToTokens for DeepCopyDeclsConfig {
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
            unsafe fn #fn_deep_copy_hth_ident(dest: *mut #host_view_holder_ident, src: *const #host_view_holder_ident);
            #[allow(dead_code)]
            unsafe fn #fn_deep_copy_htd_ident(dest: *mut #device_view_holder_ident, src: *const #host_view_holder_ident);
            #[allow(dead_code)]
            unsafe fn #fn_deep_copy_dth_ident(dest: *mut #host_view_holder_ident, src: *const #device_view_holder_ident);
            #[allow(dead_code)]
            unsafe fn #fn_deep_copy_dtd_ident(dest: *mut #device_view_holder_ident, src: *const #device_view_holder_ident);
        }));
    }
}

// Sub-config of deep_copy's config structure, responsible for generating a String representing the C++ code for the functions declared by DeepCopyDeclsConfig.
pub struct DeepCopyCPPConfig {
    config: Config,
}

#[allow(clippy::to_string_trait_impl)]
impl ToString for DeepCopyCPPConfig {
    fn to_string(&self) -> String {
        let raw_extension = &self.config.get_raw_extension();
        let host_extension = &self.config.get_host_extension();
        let device_extension = &self.config.get_device_extension();

        format!(
"
void deep_copy_hth_{raw_extension}(ViewHolder_{host_extension}* dest, const ViewHolder_{host_extension}* src) {{
    Kokkos::deep_copy(dest->get_view(), src->get_view());
}}

void deep_copy_dth_{raw_extension}(ViewHolder_{host_extension}* dest, const ViewHolder_{device_extension}* src) {{
    Kokkos::deep_copy(dest->get_view(), src->get_view());
}}

void deep_copy_htd_{raw_extension}(ViewHolder_{device_extension}* dest, const ViewHolder_{host_extension}* src) {{
    Kokkos::deep_copy(dest->get_view(), src->get_view());
}}

void deep_copy_dtd_{raw_extension}(ViewHolder_{device_extension}* dest, const ViewHolder_{device_extension}* src) {{
    Kokkos::deep_copy(dest->get_view(), src->get_view());
}}"
        )
    }
}
