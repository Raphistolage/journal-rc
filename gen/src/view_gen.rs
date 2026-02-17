use std::sync::Arc;

use crate::{
    config::ConfigTypeDimLayout,
    method_data::{DataDeviceMethod, DataHostMethod},
    method_extent::{ExtentDeviceMethod, ExtentHostMethod, ExtentHostMethodDeclConfig},
    method_trait::{DeviceMethods, HostMethods, MethodBridgeGenerator},
};
use proc_macro2::{Delimiter, Group, TokenStream};
use quote::{ToTokens, TokenStreamExt, format_ident, quote};
use syn::Type;

// Core structure giving acces to the different parts of deep_copy's implementation generator.
pub struct ViewGenConfig<'a> {
    config: &'a ConfigTypeDimLayout,
    host_methods: Vec<HostMethods<'a>>,
    device_methods: Vec<DeviceMethods<'a>>,
}

impl<'a> ViewGenConfig<'a> {
    pub fn new(config: &'a ConfigTypeDimLayout) -> Self {
        let host_methods = vec![
            HostMethods::Extent(ExtentHostMethod::new(config)),
            HostMethods::Data(DataHostMethod::new(config)),
        ];
        let device_methods = vec![
            DeviceMethods::Extent(ExtentDeviceMethod::new(config)),
            DeviceMethods::Data(DataDeviceMethod::new(config)),
        ];
        ViewGenConfig {
            config,
            host_methods,
            device_methods,
        }
    }
}

impl<'a> ViewGenConfig<'a> {
    fn get_host_methods_decl_config(&self) -> impl ToTokens {
        MethodsHostDeclsConfig {
            host_methods: &self.host_methods,
        }
    }

    fn get_device_methods_decl_config(&self) -> impl ToTokens {
        MethodsDeviceDeclsConfig {
            device_methods: &self.device_methods,
        }
    }

    fn get_host_methods_rust_impl_config(&self) -> impl ToTokens {
        MethodsHostRustImplConfig {
            host_methods: &self.host_methods,
        }
    }

    fn get_device_methods_rust_impl_config(&self) -> impl ToTokens {
        MethodsDeviceRustImplConfig {
            device_methods: &self.device_methods,
        }
    }
    fn get_methods_cpp_impl_config(&self) -> impl ToString {
        MethodsCPPConfig {
            config: self.config,
        }
    }
}

// Sub-config of the view's config structure, handling the generation of the declarations of the functions called by the view's methods, inside the generated Cxx bridge, with a strongly typed identifier..
pub struct MethodsHostDeclsConfig<'a> {
    host_methods: &'a Vec<HostMethods<'a>>,
}

impl<'a> ToTokens for MethodsHostDeclsConfig<'a> {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        for method in self.host_methods {
            method.decl_to_tokens(tokens);
        }
    }
}

// Sub-config of the view's config structure, handling the generation of the declarations of the functions called by the view's methods, inside the generated Cxx bridge, with a strongly typed identifier..
pub struct MethodsDeviceDeclsConfig<'a> {
    device_methods: &'a Vec<DeviceMethods<'a>>,
}

impl<'a> ToTokens for MethodsDeviceDeclsConfig<'a> {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        for method in self.device_methods {
            method.decl_to_tokens(tokens);
        }
    }
}

// Sub-config of deep_copy's config structure, handling the generation of the declarations of the deep_copy functions accross the bridge, with a strongly typed identifier.
pub struct MethodsHostRustImplConfig<'a> {
    host_methods: &'a Vec<HostMethods<'a>>,
}

impl<'a> ToTokens for MethodsHostRustImplConfig<'a> {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        for method in self.host_methods {
            method.impl_to_tokens(tokens);
        }
    }
}

// Sub-config of deep_copy's config structure, handling the generation of the declarations of the deep_copy functions accross the bridge, with a strongly typed identifier.
pub struct MethodsDeviceRustImplConfig<'a> {
    device_methods: &'a Vec<DeviceMethods<'a>>,
}

impl<'a> ToTokens for MethodsDeviceRustImplConfig<'a> {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        for method in self.device_methods {
            method.impl_to_tokens(tokens);
        }
    }
}

pub struct ViewImplConfig<'a> {
    config: &'a ConfigTypeDimLayout,
    host_methods_impl_config: MethodsHostRustImplConfig<'a>,
    device_methods_impl_config: MethodsDeviceRustImplConfig<'a>,
}

impl<'a> ToTokens for ViewImplConfig<'a> {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        let data_type: Type = self.config.get_data_type();
        let dim_ty: Type = syn::parse_str(&self.config.get_dimension_string()).unwrap();
        let layout: Type = syn::parse_str(&self.config.get_layout()).unwrap();
        let host_view_holder_ident = &self.config.get_host_view_holder_ident();
        let device_view_holder_ident = &self.config.get_device_view_holder_ident();
        let host_view_holder_extension_ident = &self.config.get_host_view_holder_ext_ident();
        let device_view_holder_extension_ident = &self.config.get_device_view_holder_ext_ident();

        let host_extension = &self.config.get_host_extension();
        let device_extension = &self.config.get_device_extension();

        let fn_create_host_ident = format_ident!("create_view_{}", host_extension);
        let fn_create_device_ident = format_ident!("create_view_{}", device_extension);
        let fn_get_at_ident = format_ident!("get_at_{}", host_extension);
        let fn_get_at_args = &self.config.get_args_idents();
        let index_args = &self.config.get_args_types();

        let host_methods_implem = &self.host_methods_impl_config;
        let device_methods_implem = &self.device_methods_impl_config;

        tokens.append(Group::new(Delimiter::None, quote! {
            impl View<#data_type, #dim_ty, #layout, HostSpace> {
                #[allow(dead_code)]
                pub fn from_shape<U: Into<#dim_ty>>(shape: U, data: &[#data_type]) -> Self {
                    let dims: #dim_ty = shape.into();
                    Self{
                        view_holder: ViewHolder::#host_view_holder_extension_ident(unsafe {#fn_create_host_ident(dims.into(), data)}),
                        _marker: PhantomData,
                    }
                }

                #[allow(dead_code)]
                pub fn get_view(&self) -> *const #host_view_holder_ident {
                    match self.view_holder {
                        ViewHolder::#host_view_holder_extension_ident(v) => v as *const _,
                        _ => unreachable!(),
                    }
                }
                #host_methods_implem
            }

            #[allow(unused_parens)]
            impl Index<(#(#index_args),*)> for View<#data_type, #dim_ty, #layout, HostSpace> {
                type Output = #data_type;

                fn index(&self, (#(#fn_get_at_args),*): (#(#index_args),*)) -> &Self::Output {
                    match self.view_holder {
                        ViewHolder::#host_view_holder_extension_ident(v) => unsafe {
                            #fn_get_at_ident(v as *const _, #(#fn_get_at_args),*)
                        },
                        _ => unreachable!(),
                    }
                }
            }

            impl View<#data_type, #dim_ty, #layout, DeviceSpace> {
                #[allow(dead_code)]
                pub fn from_shape<U: Into<#dim_ty>>(shape: U, data: &[#data_type]) -> Self {
                    let dims: #dim_ty = shape.into();
                    Self{
                        view_holder: ViewHolder::#device_view_holder_extension_ident(unsafe {#fn_create_device_ident(dims.into(), data)}),
                        _marker: PhantomData,
                    }
                }

                #[allow(dead_code)]
                pub fn get_view(&self) -> *const #device_view_holder_ident {
                    match self.view_holder {
                        ViewHolder::#device_view_holder_extension_ident(v) => v as *const _,
                        _ => unreachable!(),
                    }
                }

                #device_methods_implem
            }
        }));
    }
}

// Sub-config of deep_copy's config structure, responsible for generating a String representing the C++ code for the functions declared by DeepCopyDeclsConfig.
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
