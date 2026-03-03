use quote::ToTokens;

/// Trait for generating bridge code for a Kokkos function (e.g. `deep_copy`, `create_mirror`).
///
/// Implementors provide CXX bridge declarations, Rust implementation's match arms, and C++ implementations.
pub trait FunctionBridgeGenerator {
    /// Returns a [`ToTokens`] config for the function declarations in the CXX bridge.
    fn get_func_decls_config(&self) -> impl ToTokens;
    /// Returns a [`ToTokens`] config for the match arms in the user-accessible Rust function.
    fn get_func_matchs_config(&self) -> impl ToTokens;
    /// Returns a [`ToString`] config producing the C++ implementation of the function.
    fn get_func_cpp_config(&self) -> impl ToString;
}
