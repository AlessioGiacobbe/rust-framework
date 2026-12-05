use std::pin::Pin;
use std::task::{self, Poll};

use axum_core::body::Body;
use bytes::Bytes;
use futures_util::FutureExt;
use http_body::{Body as HttpBody, Frame, SizeHint};
use tracing::Span;

use super::Context;
use crate::context::Internals;

pub struct InContext {
    body: Body,
    context: Context,
    span: Span,
    cut_off: Option<Pin<Box<dyn Future<Output = ()> + Send>>>,
}

impl std::fmt::Debug for InContext {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("InContext").finish_non_exhaustive()
    }
}

impl InContext {
    pub fn wrap(body: Body, context: Context, span: Span) -> Body {
        if body.is_end_stream() {
            return body;
        }

        Body::new(Self {
            body,
            context,
            span,
            cut_off: None,
        })
    }
}

impl HttpBody for InContext {
    type Data = Bytes;
    type Error = axum_core::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut task::Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, axum_core::Error>>> {
        let this = self.get_mut();

        if this.context.is_cut_off() {
            this.body = Body::empty();
            return Poll::Ready(Some(Err(axum_core::Error::new(
                "the server stopped before the response was sent",
            ))));
        }

        let _entered = (!this.span.is_disabled()).then(|| this.span.enter());
        this.context.clone().sync_scope(|| {
            if let Some(cut_off) = this.cut_off.as_mut()
                && cut_off.as_mut().poll(cx).is_ready()
            {
                this.body = Body::empty();
                return Poll::Ready(Some(Err(axum_core::Error::new(
                    "the server stopped before the response was sent",
                ))));
            }

            let polled = crate::errors::panic::catch_unwind_sync(|| Pin::new(&mut this.body).poll_frame(cx));
            match polled {
                Ok(Poll::Pending) => {
                    let cut_off = this
                        .cut_off
                        .get_or_insert_with(|| Box::pin(this.context.cutting_off().fuse()));
                    if cut_off.as_mut().poll(cx).is_ready() {
                        this.body = Body::empty();
                        return Poll::Ready(Some(Err(axum_core::Error::new(
                            "the server stopped before the response was sent",
                        ))));
                    }
                    Poll::Pending
                }
                Ok(ready) => ready,
                Err(panicked) => {
                    this.body = Body::empty();
                    this.context.report(crate::errors::panic::into_error(&*panicked));

                    Poll::Ready(Some(Err(axum_core::Error::new("the response's body panicked"))))
                }
            }
        })
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}
