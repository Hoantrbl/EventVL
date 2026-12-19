# EventVL implementation notes

## Interpretation of the TMM manuscript

The original scripts had several different settings. The paper takes precedence for the main recipes.

- **Temporal split.** Sections III-A and V-A specify 40,000 events per N-ImageNet window and 20,000 for N-Caltech101, with multipliers 1 and 2. Both scales read the same original stream. The implementation retains three fine and two coarse windows from the source recipe. Short windows render only real events. Missing views use a white background. The last view aggregates the full stream, including events beyond the fixed windows.
- **Spatial split.** Only the aggregate event view and its paired image are tiled. The grid has one to six tiles at 448 pixels each. The original thumbnail option adds the global view for multi-tile layouts. Temporal frames use a single view each.
- **Cross-view attention.** The paper describes information exchange between event views without specifying the attention layout. This implementation concatenates the patch embeddings of one example before the existing ViT attention blocks and selects its spatial views afterwards. It reuses the same parameters. Earlier independent view encoding discarded temporal features before they could affect retained tokens. Joint attention can increase GPU memory use and change outputs for earlier checkpoints.
- **Video.** HARDVS and DSEC use up to 14 uniformly spaced frames in temporal order. Frame-level alignment skips ESR. HARDVS filenames are sorted numerically and DSEC follows the annotation order. Paired sequences must have matching frame order and equal lengths before sampling.
- **Objectives.** The event-only and averaged event/image branches share the decoder. Equation 5 averages their text losses and adds cosine distance, with both weights set to one. Mismatched token counts raise an error.
- **Data and optimization.** The manuscript gives one dataset sampling ratio. Both main manifests use 0.6 for N-ImageNet, 0.3 for HARDVS and 0.1 for DSEC. Length grouping follows the resampled indices. The source QA configuration used 0.2/0.4/0.4 and a caption subset. Its caption fallback has been removed. The launcher retains the source effective batch size, learning rate and one epoch per main stage. These are implementation defaults.
- **QA.** The stage 2 training loader and QA exporter accept the original caption-prefixed 11- or 21-pair format and remove the first caption. The paper describes GPT-based review on a 1–5 scale. The exact judge prompt and version were not established. The optional judge uses a reconstructed rubric. Submission requires an explicit flag.

## Release choices

- Figure 1 fixes the layout at three fine windows and two coarse windows. Their coverage limits are 120,000 and 160,000 events for N-ImageNet, or 60,000 and 80,000 for N-Caltech101. The formula in the text leaves rounding unspecified.
- Rendering uses one 640 × 480 sensor plane for N-ImageNet and the full stream extent for N-Caltech101. Every window maps the same rectangle to the paired image dimensions. Event-only input uses the native plane. This deterministic scaling assumes corresponding fields of view. It cannot establish optical calibration.
- Fresh stage 1 runs add fixed sinusoidal slot codes to the five temporal views before shared attention. The codes scale with the token root mean square and add no trainable weights. The paper leaves the encoding unspecified. Use `--temporal_encoding legacy` to disable it. Stage 2 restores the saved setting. Checkpoints without this field default to legacy during restoration and inference.
- Video pairing checks the ordered numeric suffix of every frame stem, or the full stem when no numeric suffix exists. This verifies filenames only. It cannot certify sensor synchronization.
- The paper gives a batch size of 2. The source launcher interprets that as per device, with 32 accumulation steps on 8 devices. The effective 512 is a recipe choice.
- The cosine objective averages over retained tokens, so larger grids and longer clips contribute more tokens. Stage 2 freezes both encoders and the projector, making this term constant with respect to the decoder parameters.

## Compatibility and scope

The core training and evaluation paths retain the InternVL module hierarchy, original tokenizer prompts, and parameter names. Existing checkpoints can be selected by path. A full historical checkpoint has not been validated against the changed preprocessing and attention behavior.

The auxiliary manifests `caltech_caption.json` and `dvs-human.json` require independent external inputs. The TMM recipes reserve N-Caltech101 for transfer evaluation and omit DVS-Human. The optional CLIP training, retrieval and LoRA merge scripts are retained separately from the main recipes. Dataset generation notebooks, upstream benchmark collections, historical launchers, outputs and editor settings remain in the original workspace. The source package excludes external data and checkpoints. Third-party code and models remain subject to their respective terms.

## Entry points and compatibility

The training scripts share `eventvl/training.py`. The default loss coefficients are both 1.0. The main image-event datasets use the same spatial split as caption evaluation. Invalid pairs raise an error with the record index instead of silently substituting another example. The optional CLIP baseline is separate from the paper recipes.

The InternLM and InternVL prompt strings remain unchanged for tokenizer and checkpoint compatibility. The directory and class names of these upstream backbones are retained.
