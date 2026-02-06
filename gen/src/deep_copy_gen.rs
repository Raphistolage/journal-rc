use crate::parser::{Dimension, Layout, ViewDataType};
use proc_macro2::{Delimiter, Group, TokenStream};
use quote::{ToTokens, TokenStreamExt, format_ident, quote};
use syn::Ident;

// Core structure that holds the different parts of deep_copy's implementation generator.
// Each of the sub-config implement either ToTokens (match_config & decls_config) or ToString (cpp_config).
pub struct DeepCopyConfig {
    pub match_config: DeepCopyMatchConfig,
    pub decls_config: DeepCopyDeclsConfig,
    pub cpp_config: DeepCopyCPPConfig,
}

impl DeepCopyConfig {
    pub fn new(data_type: &ViewDataType, dimension: &Dimension, layout: &Layout) -> Self {
        let raw_extension = format!(
            "{}_{}_{}",
            data_type.to_string(),
            dimension.to_string(),
            layout.to_string()
        );
        let raw_view_holder_extension = format!(
            "{}{}{}",
            data_type.to_string().to_uppercase(),
            dimension.to_string(),
            layout.to_string()
        );
        let host_extension = format!("{}_HostSpace", raw_extension);
        let device_extension = format!("{}_DeviceSpace", raw_extension);

        let host_view_holder_extension_ident =
            format_ident!("{}HostSpace", raw_view_holder_extension);
        let host_view_holder_ident = format_ident!("ViewHolder_{}", &host_extension);

        let device_view_holder_extension_ident =
            format_ident!("{}DeviceSpace", raw_view_holder_extension);
        let device_view_holder_ident = format_ident!("ViewHolder_{}", &device_extension);

        DeepCopyConfig {
            match_config: DeepCopyMatchConfig {
                raw_extension: raw_extension.clone(),
                host_view_holder_extension_ident,
                device_view_holder_extension_ident,
            },
            decls_config: DeepCopyDeclsConfig {
                raw_extension: raw_extension.clone(),
                host_view_holder_ident,
                device_view_holder_ident,
            },
            cpp_config: DeepCopyCPPConfig {
                raw_extension,
                host_extension,
                device_extension,
            },
        }
    }
}

// Sub-config of deep_copy's config structure, handling the generation of the enum's match inside the generated, user accessible, function 'deep_copy'.
pub struct DeepCopyMatchConfig {
    raw_extension: String,
    host_view_holder_extension_ident: Ident,
    device_view_holder_extension_ident: Ident,
}

impl ToTokens for DeepCopyMatchConfig {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        let host_view_holder_extension_ident = &self.host_view_holder_extension_ident;
        let device_view_holder_extension_ident = &self.device_view_holder_extension_ident;

        let fn_deep_copy_hth_ident = format_ident!("deep_copy_hth_{}", &self.raw_extension);
        let fn_deep_copy_htd_ident = format_ident!("deep_copy_htd_{}", &self.raw_extension);
        let fn_deep_copy_dth_ident = format_ident!("deep_copy_dth_{}", &self.raw_extension);
        let fn_deep_copy_dtd_ident = format_ident!("deep_copy_dtd_{}", &self.raw_extension);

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
    raw_extension: String,
    host_view_holder_ident: Ident,
    device_view_holder_ident: Ident,
}

impl ToTokens for DeepCopyDeclsConfig {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        let host_view_holder_ident = &self.host_view_holder_ident;
        let device_view_holder_ident = &self.device_view_holder_ident;

        let fn_deep_copy_hth_ident = format_ident!("deep_copy_hth_{}", self.raw_extension);
        let fn_deep_copy_htd_ident = format_ident!("deep_copy_htd_{}", self.raw_extension);
        let fn_deep_copy_dth_ident = format_ident!("deep_copy_dth_{}", self.raw_extension);
        let fn_deep_copy_dtd_ident = format_ident!("deep_copy_dtd_{}", self.raw_extension);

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
    raw_extension: String,
    host_extension: String,
    device_extension: String,
}

#[allow(clippy::to_string_trait_impl)]
impl ToString for DeepCopyCPPConfig {
    fn to_string(&self) -> String {
        let raw_extension = &self.raw_extension;
        let host_extension = &self.host_extension;
        let device_extension = &self.device_extension;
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
