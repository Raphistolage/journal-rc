extern crate proc_macro;
use proc_macro::TokenStream;
use quote::quote;

/// Proc macro that declares Kokkos View configurations and includes the generated code in the calling file.
///
/// Takes a comma-separated list of `(DataType, Dimension, Layout)` tuples, which represent the desired View's configurations.
#[proc_macro]
pub fn krokkos_init_configs(_tokens: TokenStream) -> TokenStream {
    let tokens = quote! {
        include!(concat!(env!("OUT_DIR"), "/../../../../krokkosbridge/krokkos_bridge.rs"));
    };
    tokens.into()
}
