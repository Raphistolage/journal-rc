use crate::parser::{Dimension, Layout, ViewDataType};
use quote::format_ident;
use syn::Ident;

// Struct holding the data_type, the dimension and the layout of a View to be implemented.
// This struct gives access to different methods to generate the Idents, Types and Strings necessary for the code generation in gen/src/lib.rs
#[derive(Debug, Clone, Copy)]
pub struct ConfigTypeDimLayout {
    data_type: ViewDataType,
    dimension: Dimension,
    layout: Layout,
}

impl ConfigTypeDimLayout {
    pub fn new(data_type: ViewDataType, dimension: Dimension, layout: Layout) -> Self {
        ConfigTypeDimLayout {
            data_type,
            dimension,
            layout,
        }
    }

    // Returns a concatenation of the data_type, the dimension and the layout, separated by '_', in a String.
    // Used for the functions, structs and enums declarations.
    pub fn get_raw_extension(&self) -> String {
        format!(
            "{}_{}_{}",
            self.data_type.to_string(),
            self.dimension.to_string(),
            self.layout.to_string()
        )
    }

    // Returns a concatenation of the data_type, the dimension, the layout and 'HostSpace', separated by '_', in a String.
    // Used for the functions, structs and enums declarations for the View<T,D,L, HostSpace>.
    pub fn get_host_extension(&self) -> String {
        format!(
            "{}_{}_{}_HostSpace",
            self.data_type.to_string(),
            self.dimension.to_string(),
            self.layout.to_string()
        )
    }

    // Returns a concatenation of the data_type, the dimension, the layout and 'DeviceSpace', separated by '_', in a String.
    // Used for the functions, structs and enums declarations for the View<T,D,L, DeviceSpace>.
    pub fn get_device_extension(&self) -> String {
        format!(
            "{}_{}_{}_DeviceSpace",
            self.data_type.to_string(),
            self.dimension.to_string(),
            self.layout.to_string()
        )
    }

    // Returns a concatenation of the data_type, the dimension, the layout and 'HostSpace' without any separator, in a String.
    // Used for the functions, structs and enums declarations for the View<T,D,L, HostSpace>.
    pub fn get_host_view_holder_ext_ident(&self) -> Ident {
        format_ident!(
            "{}{}{}HostSpace",
            self.data_type.to_string().to_uppercase(),
            self.dimension.to_string(),
            self.layout.to_string()
        )
    }

    // Returns a concatenation of the data_type, the dimension, the layout and 'DeviceSpace' without any separator, in a String.
    // Used for the functions, structs and enums declarations for the View<T,D,L, DeviceSpace>.
    pub fn get_device_view_holder_ext_ident(&self) -> Ident {
        format_ident!(
            "{}{}{}DeviceSpace",
            self.data_type.to_string().to_uppercase(),
            self.dimension.to_string(),
            self.layout.to_string()
        )
    }

    // Returns a concatenation of 'ViewHolder', the data_type, the dimension, the layout and 'HostSpace', separated by '_', in a String.
    // Used for the functions, structs and enums declarations for the View<T,D,L, HostSpace>.
    pub fn get_host_view_holder_ident(&self) -> Ident {
        format_ident!("ViewHolder_{}", self.get_host_extension())
    }

    // Returns a concatenation of 'ViewHolder', the data_type, the dimension, the layout and 'DeviceSpace', separated by '_', in a String.
    // Used for the functions, structs and enums declarations for the View<T,D,L, DeviceSpace>.
    pub fn get_device_view_holder_ident(&self) -> Ident {
        format_ident!("ViewHolder_{}", self.get_device_extension())
    }
}
