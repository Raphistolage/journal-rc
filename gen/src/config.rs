use crate::parser::{Dimension, Layout, ToCppTypeStr, ViewDataType};
use quote::format_ident;
use syn::{Ident, Type};

#[derive(Debug, Clone, Copy)]
pub struct Config {
    data_type: ViewDataType,
    dimension: Dimension,
    layout: Layout,
}

impl Config {
    pub fn new(data_type: ViewDataType, dimension: Dimension, layout: Layout) -> Self {
        Config {
            data_type,
            dimension,
            layout,
        }
    }

    pub fn get_data_type(&self) -> String {
        self.data_type.to_string()
    }

    pub fn get_layout(&self) -> String {
        self.layout.to_string()
    }

    pub fn get_dimension_string(&self) -> String {
        self.dimension.to_string()
    }

    pub fn get_cpp_type(&self) -> String {
        self.data_type.cpp_type()
    }

    pub fn get_dim_u8(&self) -> u8 {
        (&self.dimension).into()
    }

    pub fn get_raw_extension(&self) -> String {
        format!(
            "{}_{}_{}",
            self.data_type.to_string(),
            self.dimension.to_string(),
            self.layout.to_string()
        )
    }

    #[allow(dead_code)]
    pub fn get_raw_view_holder_extension(&self) -> String {
        format!(
            "{}{}{}",
            self.data_type.to_string().to_uppercase(),
            self.dimension.to_string(),
            self.layout.to_string()
        )
    }

    pub fn get_host_extension(&self) -> String {
        format!(
            "{}_{}_{}_HostSpace",
            self.data_type.to_string(),
            self.dimension.to_string(),
            self.layout.to_string()
        )
    }

    pub fn get_device_extension(&self) -> String {
        format!(
            "{}_{}_{}_DeviceSpace",
            self.data_type.to_string(),
            self.dimension.to_string(),
            self.layout.to_string()
        )
    }

    pub fn get_host_view_holder_ext_ident(&self) -> Ident {
        format_ident!(
            "{}{}{}HostSpace",
            self.data_type.to_string().to_uppercase(),
            self.dimension.to_string(),
            self.layout.to_string()
        )
    }

    pub fn get_device_view_holder_ext_ident(&self) -> Ident {
        format_ident!(
            "{}{}{}DeviceSpace",
            self.data_type.to_string().to_uppercase(),
            self.dimension.to_string(),
            self.layout.to_string()
        )
    }

    pub fn get_host_view_holder_ident(&self) -> Ident {
        format_ident!("ViewHolder_{}", self.get_host_extension())
    }

    pub fn get_device_view_holder_ident(&self) -> Ident {
        format_ident!("ViewHolder_{}", self.get_device_extension())
    }

    pub fn get_args_idents(&self) -> Vec<Ident> {
        (0_usize..(&self.dimension).into())
            .map(|i| format_ident!("i{i}"))
            .collect::<Vec<Ident>>()
    }

    pub fn get_args_types(&self) -> Vec<Type> {
        let usize_ty: Type = syn::parse_str("usize").unwrap();
        (0_usize..(&self.dimension).into())
            .map(|_| usize_ty.clone())
            .collect::<Vec<Type>>()
    }
}
