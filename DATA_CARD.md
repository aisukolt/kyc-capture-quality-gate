# Data card

## Source

SmartDoc-QA, downloaded from Zenodo record 5293201. The published archive is 13.7 GB. The [dataset license](https://navidomass.univ-lr.fr/smartdoc-qa/SmartDoc-QA/SmartDoc-QA_Dataset_License.pdf) permits research use, prohibits redistribution, and requires citation of the dataset authors. This repository contains no dataset files.

Required reference: N. Nayef, M. M. Luqman, S. Prum, S. Eskenazi, J. Chazalon, and J.-M. Ogier, “SmartDoc-QA: A Dataset for Quality Assessment of Smartphone Captured Document Images — Single and Multiple Distortions,” CBDAR, 2015. DOI: [10.1109/ICDAR.2015.7333960](https://doi.org/10.1109/ICDAR.2015.7333960).

## Use in this project

Document images provide realistic smartphone-capture content. Blur, poor-lighting, and perspective labels come from the capture parameters encoded in SmartDoc-QA filenames. The quality target is the supplied Finereader character accuracy, normalized to `[0, 1]`; negative ISRI accuracy values are clipped to zero. Deterministic synthetic corruption adds glare and cut-off variants because the capture protocol does not contain those conditions.

## Splitting

The manifest hashes a source-document identifier rather than individual images. All captures of the same physical document therefore remain in the same train, validation, or test split.

## Privacy

Do not add real KTP scans or personally identifying documents. Raw data, generated manifests, and artifacts stay outside Git.

## Limitations

OCR accuracy is not a human quality rating, and the two synthetic issue classes can differ from real failures. SmartDoc-QA is not representative of every identity-document design, camera, lighting condition, device, or Indonesian e-KTP capture flow.

