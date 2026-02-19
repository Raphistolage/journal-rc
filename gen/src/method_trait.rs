use proc_macro2::{Group, TokenStream};
use quote::{ToTokens, TokenStreamExt, quote};

use crate::{
    method_create_view::{FromShapeDeviceMethod, FromShapeHostMethod},
    method_data::{DataDeviceMethod, DataHostMethod},
    method_extent::{ExtentDeviceMethod, ExtentHostMethod},
    method_get_view::{GetViewDeviceMethod, GetViewHostMethod},
};

// Trait responsible for the View's methods generation. The three parts are to be used in different quote! and String generation :
// - get_method_rust_config returns a struct implementing ToTokens, to be used in the functions declarations inside the generated Cxx bridge
// - get_method_decl_config returns a struct implementing ToTokens, to be used in the user exposed function, inside the match over the ViewHolder type.
// - get_cpp_config returns a struct implementing ToString, to be used for producing a String corresponding to the C++ implementation of the method.
pub trait MethodBridgeGenerator {
    fn get_method_rust_impl_config(&self) -> impl ToTokens;
    fn get_method_decl_config(&self) -> impl ToTokens;
    fn get_cpp_config(&self) -> impl ToString;
}

// An enum to represent any of the methods of the View<T,D,L,HostSpace>. Used to store the Methods structs inside a vector.
pub enum HostMethods<'a> {
    Extent(ExtentHostMethod<'a>),
    Data(DataHostMethod<'a>),
    GetView(GetViewHostMethod<'a>),
    FromShape(FromShapeHostMethod<'a>),
}

impl<'a> HostMethods<'a> {
    // Access method to reach the ToTokens impl of the underlying MethodDeclConfig stored in the enum's instantiation.
    pub fn decl_to_tokens(&self, tokens: &mut TokenStream) {
        match self {
            Self::Extent(m) => {
                let stream = m.get_method_decl_config();
                tokens.append(Group::new(proc_macro2::Delimiter::None, quote! {#stream}));
            }
            Self::Data(m) => {
                let stream = m.get_method_decl_config();
                tokens.append(Group::new(proc_macro2::Delimiter::None, quote! {#stream}));
            }
            Self::GetView(m) => {
                let stream = m.get_method_decl_config();
                tokens.append(Group::new(proc_macro2::Delimiter::None, quote! {#stream}));
            }
            Self::FromShape(m) => {
                let stream = m.get_method_decl_config();
                tokens.append(Group::new(proc_macro2::Delimiter::None, quote! {#stream}));
            }
        }
    }

    // Access method to reach the ToTokens impl of the underlying MethodImplConfig stored in the enum's instantiation.
    pub fn impl_to_tokens(&self, tokens: &mut TokenStream) {
        match self {
            Self::Extent(m) => {
                let stream = m.get_method_rust_impl_config();
                tokens.append(Group::new(proc_macro2::Delimiter::None, quote! {#stream}));
            }
            Self::Data(m) => {
                let stream = m.get_method_rust_impl_config();
                tokens.append(Group::new(proc_macro2::Delimiter::None, quote! {#stream}));
            }
            Self::GetView(m) => {
                let stream = m.get_method_rust_impl_config();
                tokens.append(Group::new(proc_macro2::Delimiter::None, quote! {#stream}));
            }
            Self::FromShape(m) => {
                let stream = m.get_method_rust_impl_config();
                tokens.append(Group::new(proc_macro2::Delimiter::None, quote! {#stream}));
            }
        }
    }

    // Access method to reach the ToString impl of the underlying MethodCppConfig stored in the enum's instantiation.
    pub fn cpp_impl_to_string(&self) -> String {
        match self {
            Self::Extent(m) => m.get_cpp_config().to_string(),
            Self::Data(m) => m.get_cpp_config().to_string(),
            Self::GetView(m) => m.get_cpp_config().to_string(),
            Self::FromShape(m) => m.get_cpp_config().to_string(),
        }
    }
}

// An enum to represent any of the methods of the View<T,D,L,DeviceSpace>. Used to store the Methods structs inside a vector.
pub enum DeviceMethods<'a> {
    Extent(ExtentDeviceMethod<'a>),
    Data(DataDeviceMethod<'a>),
    GetView(GetViewDeviceMethod<'a>),
    FromShape(FromShapeDeviceMethod<'a>),
}

impl<'a> DeviceMethods<'a> {
    // Access method to reach the ToTokens impl of the underlying MethodDeclConfig stored in the enum's instantiation.
    pub fn decl_to_tokens(&self, tokens: &mut TokenStream) {
        match self {
            Self::Extent(m) => {
                let stream = m.get_method_decl_config();
                tokens.append(Group::new(proc_macro2::Delimiter::None, quote! {#stream}));
            }
            Self::Data(m) => {
                let stream = m.get_method_decl_config();
                tokens.append(Group::new(proc_macro2::Delimiter::None, quote! {#stream}));
            }
            Self::GetView(m) => {
                let stream = m.get_method_decl_config();
                tokens.append(Group::new(proc_macro2::Delimiter::None, quote! {#stream}));
            }
            Self::FromShape(m) => {
                let stream = m.get_method_decl_config();
                tokens.append(Group::new(proc_macro2::Delimiter::None, quote! {#stream}));
            }
        }
    }

    // Access method to reach the ToTokens impl of the underlying MethodImplConfig stored in the enum's instantiation.
    pub fn impl_to_tokens(&self, tokens: &mut TokenStream) {
        match self {
            Self::Extent(m) => {
                let stream = m.get_method_rust_impl_config();
                tokens.append(Group::new(proc_macro2::Delimiter::None, quote! {#stream}));
            }
            Self::Data(m) => {
                let stream = m.get_method_rust_impl_config();
                tokens.append(Group::new(proc_macro2::Delimiter::None, quote! {#stream}));
            }
            Self::GetView(m) => {
                let stream = m.get_method_rust_impl_config();
                tokens.append(Group::new(proc_macro2::Delimiter::None, quote! {#stream}));
            }
            Self::FromShape(m) => {
                let stream = m.get_method_rust_impl_config();
                tokens.append(Group::new(proc_macro2::Delimiter::None, quote! {#stream}));
            }
        }
    }

    // Access method to reach the ToString impl of the underlying MethodCppConfig stored in the enum's instantiation.
    pub fn cpp_impl_to_string(&self) -> String {
        match self {
            Self::Extent(m) => m.get_cpp_config().to_string(),
            Self::Data(m) => m.get_cpp_config().to_string(),
            Self::GetView(m) => m.get_cpp_config().to_string(),
            Self::FromShape(m) => m.get_cpp_config().to_string(),
        }
    }
}
