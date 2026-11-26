//! `#[mcp::tool]`, `#[mcp::prompt]`, `#[mcp::resource]`, and `#[mcp::app]`: an async function
//! built into a primitive and registered for discovery.

use laravel_rust_macro_support::{is_named, require_async, type_argument};
use proc_macro2::TokenStream as Tokens;
use quote::{format_ident, quote, quote_spanned};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned as _;
use syn::{Attribute, Expr, ExprLit, FnArg, ItemFn, Lit, LitStr, Meta, Pat, PatType, ReturnType, Token, Type};

use crate::{conditions, documentation};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Tool,
    Prompt,
    Resource,
    App,
}

impl Kind {
    const fn attribute(self) -> &'static str {
        match self {
            Self::Tool => "tool",
            Self::Prompt => "prompt",
            Self::Resource => "resource",
            Self::App => "app",
        }
    }
}

/// An attribute's arguments: an optional URI, then options.
pub(crate) struct Options {
    uri: Option<LitStr>,
    options: Vec<Meta>,
}

impl Parse for Options {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let uri = if input.peek(LitStr) {
            let uri = input.parse()?;
            if !input.is_empty() {
                input.parse::<Token![,]>()?;
            }
            Some(uri)
        } else {
            None
        };
        let options = Punctuated::<Meta, Token![,]>::parse_terminated(input)?
            .into_iter()
            .collect();

        Ok(Self { uri, options })
    }
}

/// What a function parameter is.
#[expect(
    clippy::large_enum_variant,
    reason = "the variants live only while one function expands"
)]
enum Parameter {
    /// Part of the input, or a template variable.
    Input {
        ident: syn::Ident,
        ty: Type,
        attrs: Vec<Attribute>,
        complete: Option<Expr>,
    },
    /// A `Valid<T>`: the whole input.
    Valid(Type),
    Extractor(Type),
}

const EXTRACTORS: [&str; 9] = [
    "Inject",
    "Section",
    "Auth",
    "Authenticated",
    "Progress",
    "Request",
    "Session",
    "Bound",
    "Params",
];

fn is_extractor(ty: &Type) -> bool {
    let ty = type_argument(ty, "Option").unwrap_or(ty);
    EXTRACTORS.iter().any(|name| is_named(ty, name))
}

fn parameters(function: &mut ItemFn) -> syn::Result<Vec<Parameter>> {
    let mut parameters = Vec::new();
    for input in &mut function.sig.inputs {
        let FnArg::Typed(PatType { attrs, pat, ty, .. }) = input else {
            return Err(syn::Error::new_spanned(input, "an MCP function can't take `self`"));
        };
        let marked = attrs.iter().any(|attribute| attribute.path().is_ident("extract"));
        attrs.retain(|attribute| !attribute.path().is_ident("extract"));
        let (field, kept): (Vec<Attribute>, Vec<Attribute>) =
            std::mem::take(attrs).into_iter().partition(|attribute| {
                ["doc", "validate", "serde", "schemars", "complete"]
                    .iter()
                    .any(|name| attribute.path().is_ident(name))
            });
        *attrs = kept;
        let ty = (**ty).clone();
        if let Type::Reference(reference) = &ty {
            let owned = if is_named(&reference.elem, "str") {
                "`String`"
            } else {
                "an owned value"
            };
            return Err(syn::Error::new_spanned(
                &ty,
                format!("an MCP argument is decoded from the request, so it can't be borrowed; take {owned}"),
            ));
        }
        if let Some(inner) = type_argument(&ty, "Valid") {
            if !field.is_empty() {
                return Err(syn::Error::new_spanned(
                    &field[0],
                    "a `Valid<T>` input is documented on `T`'s fields",
                ));
            }
            parameters.push(Parameter::Valid(inner.clone()));
            continue;
        }
        // A proc macro can't see types, so `#[extract]` marks the extractors it doesn't know by name...
        if marked || is_extractor(&ty) {
            if !field.is_empty() {
                return Err(syn::Error::new_spanned(
                    &field[0],
                    "only the function's own input takes documentation, `#[validate(..)]` and `#[serde(..)]`",
                ));
            }
            parameters.push(Parameter::Extractor(ty));
            continue;
        }
        let Pat::Ident(pattern) = &**pat else {
            return Err(syn::Error::new_spanned(
                pat,
                "an MCP argument is named by a plain identifier, which becomes its name",
            ));
        };
        let mut complete = None;
        let mut attrs = Vec::new();
        for attribute in field {
            if attribute.path().is_ident("complete") {
                complete = Some(attribute.parse_args::<Expr>()?);
            } else {
                attrs.push(attribute);
            }
        }
        parameters.push(Parameter::Input {
            ident: pattern.ident.clone(),
            ty,
            attrs,
            complete,
        });
    }

    let valid = parameters
        .iter()
        .filter(|parameter| matches!(parameter, Parameter::Valid(_)))
        .count();
    let plain = parameters
        .iter()
        .any(|parameter| matches!(parameter, Parameter::Input { .. }));
    if valid > 1 || (valid == 1 && plain) {
        return Err(syn::Error::new_spanned(
            &function.sig.inputs,
            "an MCP function takes plain input parameters or one `Valid<T>`, not both",
        ));
    }

    Ok(parameters)
}

fn kebab(name: &str) -> String {
    name.trim_start_matches("r#").replace('_', "-")
}

fn string_list(value: &Expr) -> syn::Result<Vec<Tokens>> {
    let Expr::Array(array) = value else {
        return Err(syn::Error::new_spanned(value, "expected a list, such as `[..]`"));
    };
    Ok(array.elems.iter().map(|element| quote!(#element)).collect())
}

fn variants(value: &Expr, path: Tokens) -> syn::Result<Vec<Tokens>> {
    let Expr::Array(array) = value else {
        return Err(syn::Error::new_spanned(value, "expected a list, such as `[..]`"));
    };
    array
        .elems
        .iter()
        .map(|element| match element {
            Expr::Path(variant) => Ok(quote!(#path::#variant)),
            other => Err(syn::Error::new_spanned(other, "expected a variant's name")),
        })
        .collect()
}

fn boolean(meta: &Meta) -> syn::Result<bool> {
    match meta {
        Meta::Path(_) => Ok(true),
        Meta::NameValue(value) => match &value.value {
            Expr::Lit(ExprLit {
                lit: Lit::Bool(flag), ..
            }) => Ok(flag.value),
            other => Err(syn::Error::new_spanned(other, "expected `true` or `false`")),
        },
        Meta::List(list) => Err(syn::Error::new_spanned(list, "expected `true` or `false`")),
    }
}

fn value(meta: &Meta) -> syn::Result<&Expr> {
    match meta {
        Meta::NameValue(value) => Ok(&value.value),
        other => Err(syn::Error::new_spanned(other, "expected `option = value`")),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "one pass over the options and parameters builds the whole primitive"
)]
pub(crate) fn expand(kind: Kind, options: Options, mut function: ItemFn) -> syn::Result<Tokens> {
    require_async(
        &function.sig,
        format_args!(
            "`#[mcp::{}]` goes on a safe async function without generic parameters",
            kind.attribute()
        ),
    )?;
    let uri = match (kind, &options.uri) {
        (Kind::Tool | Kind::Prompt, Some(uri)) => {
            return Err(syn::Error::new_spanned(
                uri,
                format!("a {} takes no URI", kind.attribute()),
            ));
        }
        (Kind::Resource | Kind::App, None) => {
            return Err(syn::Error::new_spanned(
                &function.sig.ident,
                format!(
                    "a {} needs a URI, such as `#[mcp::{}(\"weather://guidelines\")]`",
                    kind.attribute(),
                    kind.attribute()
                ),
            ));
        }
        (_, uri) => uri.clone(),
    };
    if kind == Kind::App && uri.as_ref().is_some_and(|uri| !uri.value().starts_with("ui://")) {
        return Err(syn::Error::new_spanned(uri, "an app's URI starts with `ui://`"));
    }

    let name = function.sig.ident.clone();
    let description = documentation(&function.attrs);
    let parameters = parameters(&mut function)?;
    let conditions: Vec<Attribute> = conditions(&function.attrs).into_iter().cloned().collect();
    let output = match &function.sig.output {
        ReturnType::Type(_, ty) => quote!(#ty),
        ReturnType::Default => quote!(()),
    };

    let primitive = match kind {
        Kind::Tool => quote!(::laravel::mcp::Tool),
        Kind::Prompt => quote!(::laravel::mcp::Prompt),
        Kind::Resource | Kind::App => quote!(::laravel::mcp::Resource),
    };
    let default_name = kebab(&name.to_string());
    let mut builder = match &uri {
        Some(uri) => {
            let advertised = without_fields(&uri.value());
            quote!(#primitive::new(#advertised).name(#default_name))
        }
        None => quote!(#primitive::new(#default_name)),
    };
    if !description.is_empty() {
        builder = quote!(#builder.description(#description));
    }

    let mut app = quote!(::laravel::mcp::AppMeta::new());
    let mut checks = Vec::new();
    for option in &options.options {
        let key = option.path().get_ident().map(ToString::to_string).unwrap_or_default();
        let allowed: &[&str] = match kind {
            Kind::Tool => &[
                "name",
                "title",
                "read_only",
                "destructive",
                "idempotent",
                "open_world",
                "meta",
                "when",
                "renders",
                "visible_to",
            ],
            Kind::Prompt => &["name", "title", "meta", "when"],
            Kind::Resource => &[
                "name",
                "title",
                "mime_type",
                "audience",
                "priority",
                "last_modified",
                "meta",
                "when",
            ],
            Kind::App => &[
                "name",
                "title",
                "meta",
                "when",
                "connect_domains",
                "resource_domains",
                "frame_domains",
                "base_uri_domains",
                "permissions",
                "libraries",
                "prefers_border",
                "domain",
            ],
        };
        if !allowed.contains(&key.as_str()) {
            return Err(syn::Error::new_spanned(
                option.path(),
                format!(
                    "`{key}` isn't an option of `#[mcp::{}]`; it takes {}",
                    kind.attribute(),
                    allowed.join(", ")
                ),
            ));
        }
        builder = match key.as_str() {
            "name" => {
                let value = value(option)?;
                if uri.is_some() {
                    quote!(#builder.name(#value))
                } else {
                    quote!(#builder.__named(#value))
                }
            }
            "title" => {
                let value = value(option)?;
                quote!(#builder.title(#value))
            }
            "read_only" => {
                if boolean(option)? {
                    quote!(#builder.read_only())
                } else {
                    builder
                }
            }
            "idempotent" => {
                if boolean(option)? {
                    quote!(#builder.idempotent())
                } else {
                    builder
                }
            }
            "destructive" => {
                let flag = boolean(option)?;
                quote!(#builder.destructive(#flag))
            }
            "open_world" => {
                let flag = boolean(option)?;
                quote!(#builder.open_world(#flag))
            }
            "meta" | "mime_type" | "priority" | "last_modified" => {
                let value = value(option)?;
                let method = format_ident!("{key}");
                quote!(#builder.#method(#value))
            }
            "when" => {
                let value = value(option)?;
                quote!(#builder.when(#value))
            }
            "renders" => {
                let value = value(option)?;
                if let Expr::Path(app) = value {
                    let mut marker = app.path.clone();
                    let last = marker.segments.last_mut().expect("a path has a segment");
                    last.ident = format_ident!("__laravel_mcp_app_{}", last.ident, span = last.ident.span());
                    checks.push(quote_spanned! {value.span()=>
                        let _: ::laravel::mcp::__App = #marker;
                    });
                }
                quote!(#builder.renders(#value))
            }
            "visible_to" => {
                let values = variants(value(option)?, quote!(::laravel::mcp::Visibility))?;
                quote!(#builder.visible_to([#(#values),*]))
            }
            "audience" => {
                let Expr::Array(array) = value(option)? else {
                    return Err(syn::Error::new_spanned(
                        option,
                        "expected `audience = [User, Assistant]`",
                    ));
                };
                let roles = array
                    .elems
                    .iter()
                    .map(|role| match quote!(#role).to_string().as_str() {
                        "User" => Ok("user"),
                        "Assistant" => Ok("assistant"),
                        _ => Err(syn::Error::new_spanned(
                            role,
                            "the audience is `User`, `Assistant`, or both",
                        )),
                    })
                    .collect::<syn::Result<Vec<_>>>()?;
                quote!(#builder.audience([#(#roles),*]))
            }
            "connect_domains" | "resource_domains" | "frame_domains" | "base_uri_domains" => {
                let values = string_list(value(option)?)?;
                let method = format_ident!("{key}");
                app = quote!(#app.#method([#(#values),*]));
                builder
            }
            "permissions" => {
                let values = variants(value(option)?, quote!(::laravel::mcp::Permission))?;
                app = quote!(#app.permissions([#(#values),*]));
                builder
            }
            "libraries" => {
                let values = variants(value(option)?, quote!(::laravel::mcp::Library))?;
                app = quote!(#app.libraries([#(#values),*]));
                builder
            }
            "prefers_border" => {
                let flag = boolean(option)?;
                app = quote!(#app.prefers_border(#flag));
                builder
            }
            "domain" => {
                match value(option)? {
                    Expr::Lit(ExprLit {
                        lit: Lit::Bool(flag), ..
                    }) if !flag.value => app = quote!(#app.without_domain()),
                    domain => app = quote!(#app.domain(#domain)),
                }
                builder
            }
            _ => unreachable!("the options are checked above"),
        };
    }
    if kind == Kind::App {
        builder = quote!(#builder.app(#app));
    }

    let input = format_ident!("__laravel_mcp_input_{name}");
    let fields: Vec<Tokens> = parameters
        .iter()
        .filter_map(|parameter| match parameter {
            Parameter::Input { ident, ty, attrs, .. } => Some(quote!(#(#attrs)* pub #ident: #ty)),
            _ => None,
        })
        .collect();
    let completions: Vec<Tokens> = parameters
        .iter()
        .filter_map(|parameter| match parameter {
            Parameter::Input {
                ident,
                complete: Some(complete),
                ..
            } => {
                let argument = ident.to_string();
                Some(quote!(.complete(#argument, #complete)))
            }
            _ => None,
        })
        .collect();
    if kind == Kind::Tool && !completions.is_empty() {
        return Err(syn::Error::new_spanned(
            &name,
            "only prompts and resources complete their arguments",
        ));
    }
    let builder = quote!(#builder #(#completions)*);

    let mut arguments = Vec::new();
    let mut bindings = Vec::new();
    let mut input_struct = quote!();
    let path = quote!(::core::any::type_name_of_val(&#name));
    let built = match kind {
        Kind::Tool | Kind::Prompt => {
            let valid = parameters.iter().find_map(|parameter| match parameter {
                Parameter::Valid(ty) => Some(ty.clone()),
                _ => None,
            });
            let schema_type = match &valid {
                Some(ty) => quote!(#ty),
                None => {
                    input_struct = quote! {
                        #[doc(hidden)]
                        #[allow(non_camel_case_types, dead_code)]
                        #[derive(
                            ::laravel::validation::__private::serde::Deserialize,
                            ::laravel::validation::Validate,
                            ::laravel::mcp::schemars::JsonSchema,
                        )]
                        #[serde(crate = "::laravel::validation::__private::serde")]
                        #[schemars(crate = "::laravel::mcp::schemars")]
                        #[validate(anyone)]
                        struct #input { #(#fields,)* }
                    };
                    quote!(#input)
                }
            };
            if valid.is_none() {
                bindings.push(quote! {
                    let __laravel_input: #input = ::laravel::mcp::__input(&__laravel_parts, __laravel_arguments.clone()).await?;
                });
            }
            for (index, parameter) in parameters.iter().enumerate() {
                match parameter {
                    Parameter::Input { ident, .. } => arguments.push(quote!(__laravel_input.#ident)),
                    Parameter::Valid(ty) => {
                        let binding = format_ident!("__laravel_argument_{index}");
                        bindings.push(quote! {
                            let #binding = ::laravel::mcp::__valid::<#ty>(&__laravel_parts, __laravel_arguments.clone()).await?;
                        });
                        arguments.push(quote!(#binding));
                    }
                    Parameter::Extractor(ty) => {
                        let binding = format_ident!("__laravel_argument_{index}");
                        bindings.push(quote! {
                            let #binding = ::laravel::mcp::__extract::<#ty>(&mut __laravel_parts).await?;
                        });
                        arguments.push(quote!(#binding));
                    }
                }
            }
            let (into, schema) = match kind {
                Kind::Tool => (
                    quote!(::laravel::mcp::IntoToolResult::__into_tool_result),
                    quote! {
                        .input(::laravel::mcp::__schema::<#schema_type>())
                        .__output(<#output as ::laravel::mcp::IntoToolResult>::__output_schema())
                        .__function(#path)
                    },
                ),
                _ => (
                    quote!(::laravel::mcp::IntoMessages::__into_messages),
                    quote!(.__function(#path, ::laravel::mcp::__schema::<#schema_type>())),
                ),
            };
            quote! {
                #builder #schema
                    .__handle(|__laravel_parts, __laravel_arguments| {
                        ::std::boxed::Box::pin(async move {
                            #[allow(unused_mut)]
                            let mut __laravel_parts = __laravel_parts;
                            let _ = &__laravel_arguments;
                            #(#bindings)*
                            #into(#name(#(#arguments),*).await)
                        })
                    })
            }
        }
        Kind::Resource | Kind::App => {
            let template = uri.as_ref().expect("a resource has a URI").value();
            let variables: Vec<(String, Option<String>)> = template
                .split('{')
                .skip(1)
                .filter_map(|part| part.split_once('}').map(|(variable, _)| variable))
                .map(|variable| match variable.split_once(':') {
                    Some((name, field)) => (name.to_owned(), Some(field.to_owned())),
                    None => (variable.to_owned(), None),
                })
                .collect();
            for (variable, _) in &variables {
                if !parameters
                    .iter()
                    .any(|parameter| matches!(parameter, Parameter::Input { ident, .. } if ident == variable))
                {
                    return Err(syn::Error::new_spanned(
                        uri.as_ref(),
                        format!("the URI's `{{{variable}}}` has no parameter named `{variable}`"),
                    ));
                }
            }
            for (index, parameter) in parameters.iter().enumerate() {
                let binding = format_ident!("__laravel_argument_{index}");
                match parameter {
                    Parameter::Input { ident, ty, .. } => {
                        let variable = ident.to_string();
                        let Some((_, field)) = variables.iter().find(|(name, _)| *name == variable) else {
                            return Err(syn::Error::new_spanned(
                                ident,
                                format!(
                                    "`{variable}` isn't a variable of the URI; a resource's other parameters are extractors, such as `Inject<T>`"
                                ),
                            ));
                        };
                        let field = match field {
                            Some(field) => quote!(::core::option::Option::Some(#field)),
                            None => quote!(::core::option::Option::None),
                        };
                        bindings.push(quote! {
                            let #binding: #ty = {
                                #[allow(unused_imports)]
                                use ::laravel::mcp::{__BindModel as _, __BindValue as _};
                                let __laravel_value = __laravel_captures
                                    .iter()
                                    .find(|(__laravel_name, _)| __laravel_name == #variable)
                                    .map(|(_, __laravel_value)| __laravel_value.clone())
                                    .unwrap_or_default();
                                (&&::laravel::mcp::__Bind::<#ty>::new()).__bind(#variable, #field, __laravel_value).await?
                            };
                        });
                    }
                    Parameter::Extractor(ty) => {
                        bindings.push(quote! {
                            let #binding = ::laravel::mcp::__extract::<#ty>(&mut __laravel_parts).await?;
                        });
                    }
                    Parameter::Valid(ty) => {
                        return Err(syn::Error::new_spanned(
                            ty,
                            "a resource takes no input; its parameters are URI variables and extractors",
                        ));
                    }
                }
                arguments.push(quote!(#binding));
            }
            quote! {
                #builder
                    .__function(#path)
                    .__handle(|__laravel_parts, __laravel_read, __laravel_captures| {
                        ::std::boxed::Box::pin(async move {
                            #[allow(unused_mut)]
                            let mut __laravel_parts = __laravel_parts;
                            let _ = &__laravel_captures;
                            #(#bindings)*
                            ::laravel::mcp::IntoContents::__into_contents(#name(#(#arguments),*).await, &__laravel_read)
                        })
                    })
            }
        }
    };

    let variant = match kind {
        Kind::Tool => quote!(Tool),
        Kind::Prompt => quote!(Prompt),
        Kind::Resource | Kind::App => quote!(Resource),
    };
    let builder_fn = format_ident!("__laravel_mcp_{name}");
    let app_marker = (kind == Kind::App).then(|| {
        let marker = format_ident!("__laravel_mcp_app_{name}");
        let visibility = &function.vis;
        quote! {
            #(#conditions)*
            #[doc(hidden)]
            #[allow(non_upper_case_globals)]
            #visibility const #marker: ::laravel::mcp::__App = ::laravel::mcp::__App;
        }
    });
    function
        .attrs
        .push(syn::parse_quote!(#[allow(clippy::too_many_arguments)]));

    Ok(quote! {
        #function

        #(#conditions)*
        #input_struct

        #(#conditions)*
        #[doc(hidden)]
        #[allow(non_snake_case)]
        fn #builder_fn() -> #primitive {
            #(#checks)*
            #built
        }

        #app_marker

        #(#conditions)*
        ::laravel::__inventory::submit! {
            ::laravel::mcp::__Primitive::#variant(#builder_fn)
        }
    })
}

/// The URI template without each variable's `:field`, which RFC 6570 doesn't allow.
fn without_fields(template: &str) -> String {
    let mut advertised = String::new();
    let mut rest = template;
    while let Some(start) = rest.find('{') {
        let Some(end) = rest[start..].find('}') else {
            break;
        };
        let variable = &rest[start + 1..start + end];
        advertised.push_str(&rest[..=start]);
        advertised.push_str(variable.split_once(':').map_or(variable, |(name, _)| name));
        advertised.push('}');
        rest = &rest[start + end + 1..];
    }
    advertised.push_str(rest);

    advertised
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_primitives_have_actionable_errors() {
        for (kind, options, input, expected) in [
            (Kind::Tool, "", "fn work() {}", "safe async function"),
            (Kind::Tool, "\"x://y\"", "async fn work() {}", "takes no URI"),
            (Kind::Resource, "", "async fn read() {}", "needs a URI"),
            (
                Kind::App,
                "\"weather://x\"",
                "async fn page() {}",
                "starts with `ui://`",
            ),
            (Kind::Tool, "cache = 5", "async fn work() {}", "isn't an option"),
            (
                Kind::Tool,
                "",
                "async fn work(a: String, Valid(b): Valid<Import>) {}",
                "not both",
            ),
            (
                Kind::Resource,
                "\"w://cities/{city}\"",
                "async fn city() {}",
                "no parameter named `city`",
            ),
            (
                Kind::Resource,
                "\"w://cities\"",
                "async fn city(city: String) {}",
                "isn't a variable",
            ),
            (
                Kind::Tool,
                "",
                "async fn work(#[complete(f)] a: String) {}",
                "only prompts and resources",
            ),
            (Kind::Tool, "", "async fn work(city: &str) {}", "take `String`"),
        ] {
            let options: Options = syn::parse_str(options).unwrap();
            let error = expand(kind, options, syn::parse_str(input).unwrap()).unwrap_err();
            assert!(error.to_string().contains(expected), "{input}: {error}");
        }
    }
}
