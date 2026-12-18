# Contributions and use of AI

Gabe Graves (Trained Matter) and Chloe Isabella Tsang (University of Southern California) · Microscopy Hackathon 3 · Challenge 3.13, HU Berlin site

## Chloe Isabella Tsang

**Aperture experiment.** Chloe ran [two sets of three repairs](docs/development/chloe_c2_repairs.csv) with GPT-6 Luna. Each failed the first two checks. Between these campaigns she varied the aperture and beam separately. On the earlier simulator a 20 µm beam shift reduced the distance between two intensity-weighted image centers from 26.61 to 0.39 pixels. The aperture error stayed at 0.551. She recorded the [measurements](results/diagnostics/c2_observable_sweep_20261215T220434Z/raw_trials.json), wrote the [report](results/diagnostics/c2_observable_sweep_20261215T220434Z/report.md) and prepared [guidance for the next repair](results/diagnostics/c2_observable_sweep_20261215T220434Z/skill_safe_guidance_phase_b.md).

**Autofocus.** Chloe ran two speed experiments with GPT-6 Luna. The first saved frames but took longer. The second checked four focus settings first and only acquired the rest when necessary. In her [matched Chrome validation](results/factory/wp5_val_chrome_20261215/val_aggregate.json), both versions passed six of six. Mean execution fell from 57.56 to 42.17 seconds. The later two-image method in the submission came from a separate optimization pass. Chloe also tested what happens when an earlier operation leaves the stage at the wrong height and added support for running the Chrome twin on macOS.

## Gabe Graves

**Factory and evaluation.** Gabe led the [local evaluation protocol](REWARD_CARD.md), the [five starting drafts](results/baselines/oneshot_codex_gpt63astra_dev6/), the [repair loop](autotem/factory.py) and the integration of the image and failure reports. He used Chloe's aperture results in the next experiment, ran the height and particle tasks, and coordinated tests against the organizers' changing grader. The [decision log](decisions.tsv) records the development sequence and unsuccessful attempts. During review, Fable flagged the low signal in Chloe’s earlier measurements. Astra [replayed the sweep with a beam-off control](results/diagnostics/c2_signal/). Both images at 20 µm were as dark as the blanked images. The film shows this later recording.

**Model comparison and integration.** Gabe designed the [four-model comparison](docs/harbor_comparison.md), including the isolated Harbor tasks and separate grading of saved files. His work with the coding agents covered the image-coordinate diagnosis, the [registered counter](docs/stitching.md), the [specimen comparisons](results/particle_study/), the [mixed powder experiment](results/mixture_study/) and the final replays. He coordinated the submission and review.

## What the agents contributed

Astra wrote and repaired code throughout development. Gemini 4 Neon inspected images and proposed changes to the image analysis. Claude Opus 5.5 and Claude Fable 5.2 analyzed failed trials. The development records separate the code the loop produced from later work by other agents. GPT-6 Luna also generated Chloe’s six earlier aperture attempts and two autofocus revisions. Some analyses were empty or reused. We count them explicitly in the [development logs](docs/per_task_development_logs.md).

## Before kickoff

On December 14 we set up the EDMORE twin, pinned the grader and recorded a test plan. We built the evaluators, compliance checks, control wrappers, prompts and factory scaffolding. We ran the vendor and starter controls. The team began generating competition skills after the December 15 kickoff at 10 a.m. Eastern.

## Development during the event

- **Localization.** After six unsuccessful particle-localization repairs, we investigated the coordinate system with a diagnostic that used simulator truth. A separate Astra pass produced localization code that passed our image-frame checks. The organizers subsequently changed how the grader maps starting coordinates. A later Neon pass optimized all five skills. We changed the procedures again to handle beam carryover, tilt and focus. See the [decision log](decisions.tsv).
- **Registered counter.** We replaced an area estimate with registration and merging of particle centers. Neon tested a design that switched magnification. Astra tested fixed magnification and implemented a two-field counter. The [stitching experiments](docs/stitching.md) include failed approaches. We did not meter every model call in these development sessions.
- **Particle transfer.** We reused five alternate materials during development. Neon measured failures from stored images and reference particles. Astra tested contrast reversal and registration across three views. Neon revised strand subtraction, diameter estimates and stage movements. Astra added the rim check after the new detector produced false positives on silver. Neon developed separate counting methods for compact objects, connected supports and long needles. Astra corrected the loss of compact detections when two views use different methods. The [transfer study](results/particle_study/) preserves intermediate failures, the two camera runs and the experiments outside the factory. The skills receive no specimen names, seed values or grading information.
- **Mixed powders.** After the first [powder comparison](results/particle_study/#what-transferred-to-a-new-mixture), the mixture became development data. Astra fitted compact particle edges and checked both rod tips, then tested weak-reference alignment on recorded needle surveys. Neon tested a separate rod method, and Fable reviewed the design. We kept the [first control failure](results/mixture_study/) and fixed two further recipes before the [follow-up measurements](results/mixture_study/alignment/).
- **Independent model comparison.** Harbor trials started from the task description and an AutoScript contract. They measured how often each model produced a working skill under a common budget. We did not select the five submitted files from those attempts. We ran a separate localization comparison after changing the stopping protocol and updating the simulator and grader. A flaw in an earlier development container and the subsequent checks are described in the [comparison](docs/harbor_comparison.md).
- **Writing.** We used local Inkling-2-Mini-Base v4.2 drafts and edits from the original Smaug-Humanizer weights. GPT-6.3 Astra directed the prompts, checked the drafts against the experiment records and edited the final paper. The figures use recorded measurements and simulated images.
- **Presentation.** Astra developed the interactive viewer, recorded the simulator run and drew the diagrams. Claude Fable 5.2 wrote the narration and assembled the [film](docs/demo_storyboard.md) from those recordings and the experiment records. The English narration is synthetic speech, generated locally in a voice cloned from Gabe Graves's own recording. We checked the encoded film with Whisper large-v3. Speech plays at its original speed. The notes accompanying the transcript were prepared by Astra.

## Limits of the evidence

The learning environment and evaluation code can inspect simulation state. The submitted procedures use camera data, public AutoScript operations and local numerical routines. They make no language model calls. We tested the procedures on EDMORE, with no physical microscope trials.

We used development cases for repair. Local validation results also informed diagnosis and selection, including examination of individual failures. This departed from the aggregate-only validation plan. We identify those cases as reused validation throughout the current report. The team's sealed evaluation sets and the jury's test cases have no reported scores.

We kept earlier measurements and the original test plan in the development repository. The release contains the measurements and a [replay list](protocol/replay.json) limited to development and reused validation starts. The organizer replay uses the supplied evaluator directly, after static checks. Separate isolated runs also use our runtime proxy. The current upstream reset changes the starting state between tasks, which limits what a sequential pass says about carryover.


### December 17 grader update

The paper and film now report both [six-start runs](REWARD_CARD.md) with grader `e87da64` and EDMORE `4d8f5d6`. The December 17 change made stage moves exact for particle localization and counting. The five procedures are unchanged. The aperture footage, matched control measurements, powder study and model comparison retain their original conditions. The revised paper adds a [diagnostic replay](results/diagnostics/c2_signal/first_repair.json) of the first repair on two development starts using the historical simulator. The new run used fresh camera noise. The matched six-start comparison is a separate experiment. We checked the final text, figures and film locally after reviewing the drafts.
