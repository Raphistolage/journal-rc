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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_creates_config_with_correct_values() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);

        assert_eq!(config.data_type, ViewDataType::F64);
        assert_eq!(config.dimension, Dimension::Dim2);
        assert_eq!(config.layout, Layout::LayoutRight);
    }

    #[test]
    fn test_all_data_types() {
        let test_cases = vec![
            (ViewDataType::F64, "f64"),
            (ViewDataType::F32, "f32"),
            (ViewDataType::I64, "i64"),
            (ViewDataType::I32, "i32"),
            (ViewDataType::I16, "i16"),
            (ViewDataType::I8, "i8"),
            (ViewDataType::U64, "u64"),
            (ViewDataType::U32, "u32"),
            (ViewDataType::U16, "u16"),
            (ViewDataType::U8, "u8"),
        ];

        for (data_type, expected_prefix) in test_cases {
            let config = ConfigTypeDimLayout::new(data_type, Dimension::Dim1, Layout::LayoutRight);
            assert!(config.get_raw_extension().starts_with(expected_prefix));
        }
    }

    #[test]
    fn test_all_dimensions() {
        let test_cases = vec![
            (Dimension::Dim0, "Dim0"),
            (Dimension::Dim1, "Dim1"),
            (Dimension::Dim2, "Dim2"),
            (Dimension::Dim3, "Dim3"),
            (Dimension::Dim4, "Dim4"),
            (Dimension::Dim5, "Dim5"),
            (Dimension::Dim6, "Dim6"),
            (Dimension::Dim7, "Dim7"),
        ];

        for (dimension, expected_dim) in test_cases {
            let config =
                ConfigTypeDimLayout::new(ViewDataType::F64, dimension, Layout::LayoutRight);
            assert!(config.get_raw_extension().contains(expected_dim));
        }
    }

    #[test]
    fn test_all_layouts() {
        let config_right =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim1, Layout::LayoutRight);
        let config_left =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim1, Layout::LayoutLeft);

        assert!(config_right.get_raw_extension().contains("LayoutRight"));
        assert!(config_left.get_raw_extension().contains("LayoutLeft"));
    }

    #[test]
    fn test_get_raw_extension_f64_dim2_layout_right() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        assert_eq!(config.get_raw_extension(), "f64_Dim2_LayoutRight");
    }

    #[test]
    fn test_get_host_extension_i16_dim4_layout_right() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::I16, Dimension::Dim4, Layout::LayoutRight);
        assert_eq!(
            config.get_host_extension(),
            "i16_Dim4_LayoutRight_HostSpace"
        );
    }

    #[test]
    fn test_get_device_extension_u64_dim6_layout_right() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::U64, Dimension::Dim6, Layout::LayoutRight);
        assert_eq!(
            config.get_device_extension(),
            "u64_Dim6_LayoutRight_DeviceSpace"
        );
    }

    #[test]
    fn test_get_host_view_holder_ext_ident_u16_dim2_layout_right() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::U16, Dimension::Dim2, Layout::LayoutRight);
        assert_eq!(
            config.get_host_view_holder_ext_ident().to_string(),
            "U16Dim2LayoutRightHostSpace"
        );
    }

    #[test]
    fn test_get_device_view_holder_ext_ident_f64_dim2_layout_right() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        assert_eq!(
            config.get_device_view_holder_ext_ident().to_string(),
            "F64Dim2LayoutRightDeviceSpace"
        );
    }

    #[test]
    fn test_get_host_view_holder_ident_f64_dim2_layout_right() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        assert_eq!(
            config.get_host_view_holder_ident().to_string(),
            "ViewHolder_f64_Dim2_LayoutRight_HostSpace"
        );
    }

    #[test]
    fn test_get_device_view_holder_ident_f64_dim2_layout_right() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        assert_eq!(
            config.get_device_view_holder_ident().to_string(),
            "ViewHolder_f64_Dim2_LayoutRight_DeviceSpace"
        );
    }
}
