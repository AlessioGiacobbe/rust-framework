//! `#[mcp::input]`: a tool's input struct, with the derives it needs.

use proc_macro2::TokenStream;
use quote::quote;
use syn::punctuated::Punctuated;
use syn::{ItemStruct, Meta, Token};

pub(crate) fn expand(mut item: ItemStruct) -> syn::Result<TokenStream> {
    if !matches!(item.fields, syn::Fields::Named(_)) {
        return Err(syn::Error::new_spanned(
            &item.ident,
            "`mcp::input` requires a struct with named fields",
        ));
    }
    let settings = ["anyone", "authenticated", "authorize"];
    let authorizes = item
        .attrs
        .iter()
        .filter(|attr| attr.path().is_ident("validate"))
        .any(|attr| {
            attr.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)
                .is_ok_and(|metas| {
                    metas
                        .iter()
                        .any(|meta| settings.iter().any(|setting| meta.path().is_ident(setting)))
                })
        });
    if !authorizes {
        item.attrs.push(syn::parse_quote!(#[validate(anyone)]));
    }

    Ok(quote! {
        #[derive(
            ::laravel::validation::__private::serde::Deserialize,
            ::laravel::validation::Validate,
            ::laravel::mcp::schemars::JsonSchema,
        )]
        #[serde(crate = "::laravel::validation::__private::serde")]
        #[schemars(crate = "::laravel::mcp::schemars")]
        #item
    })
}
