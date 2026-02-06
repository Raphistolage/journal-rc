use crate::parser::{Dimension, Layout, ViewDataType};
use proc_macro2::{Delimiter, Group, TokenStream};
use quote::{ToTokens, TokenStreamExt, format_ident, quote};
use syn::Ident;

pub struct ViewConfig {
    pub types_config: ViewHolderTypesConfig,
    pub enum_config: ViewEnumConfig,
    pub decls_config: ViewFuncDeclsConfig,
    pub impls_config: ViewImplConfig,
    pub cpp_config: ViewCPPConfig,
}

impl ViewConfig {
    pub fn new() -> Self {
        todo!()
    }
}


pub struct ViewHolderTypesConfig {
    pub host_view_holder_ident: Ident,
    pub device_view_holder_ident: Ident,
}

impl ToTokens for ViewHolderTypesConfig {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        todo!()
    }
}

pub struct ViewEnumConfig {
    pub host_view_holder_ident: Ident,
    pub device_view_holder_ident: Ident,
    pub host_view_holder_extension_ident: Ident,
    pub device_view_holder_extension_ident: Ident,
}

impl ToTokens for ViewEnumConfig {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        todo!()
    }
}

pub struct ViewFuncDeclsConfig {
    pub raw_extension: String,
    pub raw_view_holder_extension: String,
    pub data_type: Ident,
    pub dim: usize,
    pub host_view_holder_ident: Ident,
    pub device_view_holder_ident: Ident,
}

impl ToTokens for ViewFuncDeclsConfig {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        todo!()
    }
}

pub struct ViewImplConfig {
    pub data_type: Ident,
    pub dim : usize,
    pub layout: Ident,
    pub host_view_holder_extension_ident: Ident,
    pub device_view_holder_extension_ident: Ident,
}

impl ToTokens for ViewImplConfig {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        todo!()
    }
}

pub struct ViewCPPConfig {
    pub raw_extension: String,
    pub cpp_type: String,
    pub dim: usize,
}

#[allow(clippy::to_string_trait_impl)]
impl ToString for ViewCPPConfig {
    fn to_string(&self) -> String {
        todo!()
    }
}