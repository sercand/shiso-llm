//! The image thread: take a job, run it to its end, report.
//!
//! One job at a time - a generation, an edit or a cut-out - in arrival
//! order: a denoising step saturates the device, so interleaving two would
//! make both slower and double the peak, and a cut-out beside a generation
//! would need room the image model's residency was not planned around.
//! The loop ends when every service handle is dropped, which is when the
//! process is done serving.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

use shiso_vision::generator::ImageStepEvent;
use tokio::sync::mpsc;

use super::{GeneratorPanicked, NoCutout, Queued, Work, WorkerDesc, refuse};
use crate::error::AppError;

/// The thread body: runs until every service handle is gone.
pub(super) fn run_worker(desc: &WorkerDesc, mut rx: mpsc::Receiver<Queued>) {
    let mut served: u64 = 0;
    while let Some(request) = rx.blocking_recv() {
        let Queued { work, reply } = request;
        // A caller that hung up while its job waited is not worth a full
        // generation: nothing is listening for the answer any more.
        if reply.is_closed() {
            continue;
        }
        let began = Instant::now();
        let (job, progress, generator) = match (work, desc.generator.as_ref()) {
            (Work::Generate { job, progress }, Some(generator)) => (job, progress, generator),
            // `admit` refuses a generation where no generator is loaded, so
            // none reaches here; were one to, it is still answered.
            (Work::Generate { .. }, None) => {
                let _gone = reply.send(Err(AppError::NoImageModel));
                continue;
            }
            (Work::Cutout { picture }, _) => {
                served += 1;
                let outcome = run_cutout(desc, &picture, served);
                tracing::info!(
                    seconds = began.elapsed().as_secs_f64(),
                    ok = outcome.is_ok(),
                    kind = "cutout",
                    "image job finished"
                );
                let _gone = reply.send(outcome);
                continue;
            }
        };
        let emit = progress.as_ref().map(|sink| {
            move |event: ImageStepEvent| {
                // A streaming caller that stopped reading does not stop the
                // generation; its final answer still goes to its reply.
                let _gone = sink.send(event);
            }
        });
        // Coerced at a binding rather than with `as`: the cast form is what
        // the compiler calls a trivial cast and warns about.
        let progress_cb: Option<&dyn Fn(ImageStepEvent)> = match &emit {
            Some(emit) => Some(emit),
            None => None,
        };
        // A panic inside the generator ends that job, not the thread: the
        // queue holds other callers who did nothing wrong.
        served += 1;
        let region = desc
            .profile
            .as_ref()
            .and_then(|sink| sink.begin(format!("{served:06}")));
        let outcome = catch_unwind(AssertUnwindSafe(|| generator.generate(&job, progress_cb)));
        let outcome = settle(outcome);
        if let Some(region) = region
            && let Some(sink) = desc.profile.as_ref()
        {
            sink.end(region, "image");
        }
        tracing::info!(
            seconds = began.elapsed().as_secs_f64(),
            ok = outcome.is_ok(),
            kind = "generation",
            "image job finished"
        );
        // `Err` here is a caller that hung up mid-generation; there is
        // nowhere left to report to.
        let _gone = reply.send(outcome);
    }
}

/// One cut-out on this thread, under the same panic guard and profile region
/// a generation gets.
fn run_cutout(
    desc: &WorkerDesc,
    picture: &[u8],
    served: u64,
) -> Result<shiso_vision::generator::GeneratedImage, AppError> {
    let Some(cutout) = desc.cutout.as_ref() else {
        return Err(AppError::internal(
            "a cut-out reached a worker that serves no remover by name",
            NoCutout,
        ));
    };
    let region = desc
        .profile
        .as_ref()
        .and_then(|sink| sink.begin(format!("{served:06}")));
    let outcome = settle(catch_unwind(AssertUnwindSafe(|| {
        shiso_models::matted::cut_out(cutout.remover.as_ref(), picture)
    })));
    if let Some(region) = region
        && let Some(sink) = desc.profile.as_ref()
    {
        sink.end(region, "cutout");
    }
    outcome
}

/// A job's outcome as its caller's answer: the generator's own refusal
/// mapped to its status, a panic to a 500 that keeps the thread alive.
fn settle(
    outcome: std::thread::Result<
        Result<shiso_vision::generator::GeneratedImage, shiso_vision::generator::ImageGenError>,
    >,
) -> Result<shiso_vision::generator::GeneratedImage, AppError> {
    match outcome {
        Ok(Ok(image)) => Ok(image),
        Ok(Err(error)) => Err(refuse(error)),
        Err(payload) => {
            // The payload is whatever `panic!` was handed; the two string
            // forms are almost all of it, and the named fallback keeps a
            // non-string payload (a `panic_any` of some struct, say) from
            // erasing the fact of the panic from the log.
            let detail = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "panicked with non-string payload".to_owned());
            tracing::error!(
                detail = detail.as_str(),
                "an image job panicked; the worker goes on"
            );
            Err(AppError::internal("image job panicked", GeneratorPanicked))
        }
    }
}
