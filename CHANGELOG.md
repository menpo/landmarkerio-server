# Changelog

For releases before 0.6.0 see the [GitHub releases](https://github.com/menpo/landmarkerio-server/releases).

## 0.6.0 (unreleased)

The server learns from the landmarks you save and proposes landmarks for the images you have not
annotated: the **auto-fit** of [landmarker.io](https://github.com/menpo/landmarker.io).

**New: auto-fit** (`pip install landmarkerio-server[fit]`, `lmio image FOLDER --fit`).
- Any [menpofit](https://github.com/menpo/menpofit) model can be served, through the `landmarkerio.fit.FitModel`
  interface (`fitter()` and `fit()`; `increment()`, `build()` and `initialize()` add learning on save, training
  from all annotations and fitting an image that has no landmarks). The server offers what the loaded model can do.
- `--fit` takes an optional YAML file (the models, their options, an initial state, whether to learn on save, ...)
  instead of more flags. There can be any number of models; every fit route exists as `/fit/models/<name>/...`, and
  without a name is the first model. `max_shape_components` and `max_appearance_components` of an AAM take one
  number or one per scale.
- Images whose landmarks were saved through the server are marked `"reviewed": true`. A model learns from them in a
  background thread, one image at a time (or on request: a single saved image, and a switch for learning on save,
  which is off unless asked for), and starts over when an image it learnt from is saved again, as an incremental
  model cannot forget.
- `GET /api/v2/fit` says whether a model is ready and what it can do. `POST /api/v2/fit/<asset>/<lm>` returns the
  landmarks the client has (saved or not) refined, and saves nothing; a fit starts from a drawn box, else from the
  landmarks if all are placed, else from the model's own suggestion. `POST /fit/train` and
  `/fit/predict/<template>` are background jobs that `GET /fit` reports.
- A **pre-fit** fits the images without saved landmarks and keeps the results as proposals (`.prefit/<model>/`),
  served as the landmarks until you save: saving accepts a proposal as it is and writes the real `.ljson` with
  `fitted_by`. A proposal is never an annotation, so nothing learns from it.
- A model that needs two images is not given one.

**Occluded landmarks.** A landmark can be marked as occluded (`metadata.visible`, 1 or 0 per landmark) and can be
placed outside the image; saving keeps the key. A model learns from the images where every landmark is inside the
image: one saved with a landmark past the edge is left out of learning (an occluded landmark inside the image is
learnt from), and the status says how many.

**Templates.**
- A group can name `anchors` (indices of the group that stay where they are when landmarker.io spaces the landmarks
  evenly along their curves) and a `spacing` (for other points, the fraction of the arc length between the anchors
  around them). Each label of the LJSON carries them with global indices; files and clients without them work as
  before. The `ibug68` template that ships with the package has them, with the mean fractions of the 300-W
  annotators.
- `connectivity: cycle` and `connectivity: 0:3` (without a list) did not work (a string was parsed a character at a
  time); they now do what the documentation says. Template files may end in `.yaml` as well as `.yml` (a `.yml` wins
  if both exist).

**Fixed.** A bare `--fit` was parsed as a path (`"."`) and read as a configuration file.
