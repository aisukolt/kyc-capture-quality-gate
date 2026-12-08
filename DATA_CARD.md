# Data card

## Source

SmartDoc-QA, downloaded from Zenodo record 5293201. The published archive is 13.7 GB and licensed under CC BY 4.0. Cite the dataset authors when publishing results.

## Use in this project

Document images provide realistic smartphone-capture content. Training labels are generated locally by applying one deterministic synthetic corruption to each sample. The clean variant has quality score 1.0; corrupted variants receive a severity-derived score.

## Splitting

The manifest hashes a group identifier rather than individual images. Related captures therefore remain in the same train, validation, or test split.

## Privacy

Do not add real KTP scans or personally identifying documents. Raw data, generated manifests, and artifacts stay outside Git.

## Limitations

Synthetic labels are not human quality ratings. SmartDoc-QA is not representative of every identity-document design, camera, lighting condition, skin tone, device, or Indonesian e-KTP capture flow.

