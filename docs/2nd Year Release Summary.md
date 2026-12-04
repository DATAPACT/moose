## Find the personal data in your documents and tables, and know how sure the answer is

**Moose 0.1.0** is now available. It helps data protection officers, data engineers and data scientists to find personal data in texts and datasets, and to describe it with the W3C Data Privacy Vocabulary (DPV), the shared vocabulary for privacy and data protection.

In this release, users can submit a document or a table and get back every mention or column that holds personal data, typed with DPV, together with a privacy report for people and one for machines. Each answer comes with a probability from a small model that runs locally, because language models on their own tend to be over-confident. Organisations can also add their own vocabularies.

Moose is a new tool developed in DataPACT, building on the Lion-Linker approach to annotation with language models. It can be deployed as a shared service, where each user's own AI provider keys stay encrypted so that the operator cannot read them, or used as a Python library that runs entirely on the user's own machine. An anonymisation mode, which masks the details that would identify a person, is already available in the latest code and will follow in the next release.

The tool is available to try at [moose-ui.zooverse.dev](https://moose-ui.zooverse.dev/) (for registered users), to deploy from [GitHub](https://github.com/DATAPACT/moose), and as the Python package `moose-annotate`. For questions, contact Roberto Avogadro (SINTEF).

More information: https://github.com/DATAPACT/moose/blob/main/docs/README.md

**Acknowledgement: The development and integration of this tool was funded by the DataPACT project, EC Horizon Europe Grant Agreement No. 101189771 (https://cordis.europa.eu/project/id/101189771)
