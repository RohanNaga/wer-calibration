# Integrating the checkpoint draft

`checkpoint_sections.tex` is a replacement body fragment for the existing course template,
not a standalone LaTeX document. `checkpoint_draft.md` is the same draft in readable form.

1. Keep the original title, authors, abstract, index terms, and document/template setup.
2. Insert the fragment after the abstract/index terms, replacing the existing Data,
   Methodology, Experiments, and Expected Results sections. Do not append it to those
   sections: that would duplicate the methods and retain stale progress statements.
3. Keep the TA/instructor discussion section afterward.
4. Merge `checkpoint_refs.bib` into the existing `.bib`, or upload it alongside the existing
   bibliography and add `checkpoint_refs` to the existing `\bibliography{...}` list.
5. Preserve the template's bibliography style. Ensure `amsmath` is loaded once.
6. Compile in Overleaf and check references, equation widths and page breaks. This fragment
   has had structural and citation-key checks, but has not been compiled in your template.

## Evidence boundary

The draft reports only evidence established in this chat: environment setup, checkpoint
downloads, the synthetic Delta smoke run, 28 local offline checks, and a scheduler-maintenance
block before any job IDs were recorded. It does not claim real-data transcription, measured
ASR WER, or completed cross-corpus calibration results. Teammates' separately saved real-data
checks may be added if their inputs and outcomes can be documented.

Implementation is described as being in the local experiment bundle, not as already pushed
to the shared GitHub repository. Replace this status only after the shared repository is updated.

The synthetic fixture is identified as artificial transcripts and counts, not synthesized
speech audio. Its zero-error ratio prediction is a construction check, not a model comparison.

## Literature verification notes

- The introduction includes directly related ASR IRT work by Oliveira and Prudencio:
  *Computer Speech & Language* 95, article 101817, issue year 2026; DOI
  `10.1016/j.csl.2025.101817`. The DOI contains 2025 because it was available online before
  the 2026 issue. The publisher preview/abstract supports the description of synthesized
  speech, noise conditions, and IRT-based speech difficulty; the full article was not accessed.
- The draft makes no claim that this project is the first application of IRT to ASR.
  Its stated research task is held-out-model cross-dataset WER prediction on natural speech.
- The AMI bibliography uses the 2006 publication year for the revised MLMI 2005 proceedings.
- The wav2vec 2.0 PDF lists Henry Zhou; some proceedings metadata instead lists Yuhao Zhou.
  The bibliography follows the paper PDF and author research pages.
- The other references were checked against their publisher, ACL Anthology, corpus-author,
  or official model-card pages. Bibliographic fields not verified were omitted.

## Optional shortening

For a more compact checkpoint, retain the full Introduction, pilot setup, ratio and IRT
equations, and current-progress paragraphs. Shorten the data-source repository list and
limitations discussion first. Do not replace the missing real-data results with the
synthetic numbers presented as benchmark evidence.
