# InCISe: In-Context Computed Tomography Image Segmentation

Used in two papers:

- C.L.E. Laane\*, J.S. Pratap\*, R.C. Cross, O.Y.J. Shen, M.M.E. Wijffels, N.C. Chen, A.R. Bhashyam. Quantitative Mapping of the Distal Radius to Aid Screw Selection for Volar Plate Fixation and Single-use Distal Radius Kits. *Journal of the American Academy of Orthopaedic Surgeons*. [10.5435/JAAOS-D-25-00250](https://doi.org/10.5435/JAAOS-D-25-00250) (\*equal contribution)
- C.L.E. Laane, F.V. Raasveld, H.H. de Klerk, D.T. Weigel, J.S. Pratap, N.C. Chen, K.R. Eberlin. Anatomy of Lister's Tubercle: Implications for Volar Locked Plating of the Distal Radius. *HAND*. [10.1177/15589447241284783](https://doi.org/10.1177/15589447241284783)

<img src="figure.png" width="100%" alt="Two labeled example slices, then three slices of a scan with the same region outlined">

<sub>Illustration with synthetic slices.</sub>

Segments a region through a CT scan from a few labeled slices, without training. [SegGPT](https://arxiv.org/abs/2304.03284) runs slice by slice, prompted with the labeled slices and its own previous masks.

## Running

    pip install -r requirements.txt
    python make_example.py    # writes a small synthetic data set
    bash config.sh            # SegGPT weights and dependencies

Put the weights at `InCISe/seggpt_vit_large.pth`, then run `segment.ipynb` (GPU). To use your own scan, replace the files in `datasets/`:

- `query/<scan>_<slice>.png`: slices to segment
- `support/images/`, `support/masks/`: labeled slices
- `output/<scan>_0.png`: mask of the first slice

`prep_train_dataset.py` converts DICOM series to PNG slices.

## Data

Patient scans and records are not shared.

## License

MIT. `InCISe/models.py` and `InCISe/util/vitdet_utils.py` are from [SegGPT](https://github.com/baaivision/Painter) (MIT, `LICENSE-SegGPT`); `InCISe/engine.py` is adapted from it. If you use this code, please cite SegGPT and the relevant paper.
