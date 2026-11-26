//! `#[mcp::server]`: the function that configures a server, registered for discovery.

use proc_macro2::TokenStream;
use quote::quote;
use syn::{ItemFn, ReturnType};

use crate::{conditions, documentation};

pub(crate) fn expand(function: ItemFn) -> syn::Result<TokenStream> {
    let signature = &function.sig;
    if signature.asyncness.is_some()
        || !signature.generics.params.is_empty()
        || !matches!(signature.output, ReturnType::Default)
    {
        return Err(syn::Error::new_spanned(
            signature,
            "a server function is a function such as `fn server(server: &mut Server)`",
        ));
    }
    let name = &signature.ident;
    let call = match signature.inputs.len() {
        1 => quote!(#name(__laravel_server)),
        2 => quote!(#name(__laravel_server, __laravel_config)),
        _ => {
            return Err(syn::Error::new_spanned(
                &signature.inputs,
                "a server function takes the `&mut Server`, and optionally the `&Config`",
            ));
        }
    };
    let instructions = documentation(&function.attrs);
    let conditions = conditions(&function.attrs);

    Ok(quote! {
        #function

        #(#conditions)*
        ::laravel::__inventory::submit! {
            ::laravel::mcp::__ServerRegistration {
                path: || ::core::any::type_name_of_val(&#name),
                instructions: #instructions,
                version: ::core::env!("CARGO_PKG_VERSION"),
                configure: |__laravel_server, __laravel_config| { let _ = &__laravel_config; #call },
            }
        }
    })
}
