# FLIRT: a Foliar Layered Infrared Radiative Transfer model 

FLIRT is a leaf radiative transfer model that simulates the reflectance spectra in the thermal infrared domain ($8-14 \mu m$) from several biophyiscal parameters:

- Leaf water content ($C_{water}$) expressed in $g.cm^{-2}$.
- Leaf dry matter content ($C_{drymatter}$) expressed in $g.cm^{-2}$.
- Cuticle thickness $d_1$ in $\mu m$.
- Abundances $\alpha$, $\beta$, $\gamma$, $\delta$ that allow to calculate the extinction coefficient $\kappa_1(\lambda)$. 


![screenshot](image/flirt_model.png)

## Installation

First, you need to clone the repository:

```
git clone https://src.koda.cnrs.fr/smj4wzsy/flirt.git
```

Pixi is used to manage the python environment. To install it refer to [text](https://pixi.sh/latest/).

Install the project dependencies:

```
cd flirt/
pixi install
```

Then, you need to active the environment:

```
pixi shell
```

## Usage

You can run FLIRT in 3 modes:

- forward: The model takes as input: water and dry matter content $C_{water}$, $C_{drymatter}$, the cuticle thickness $d_1$ and abundances $\alpha$, $\beta$, $\gamma$, $\delta$. It simulates the reflectance spectrum between $8-14 \mu m$. 
- calibration: This mode enables to calibrate the parameters $K_{drymatter}(\lambda)$, $n_1(\lambda)$ and $n_2(\lambda)$ using $C_{water}$, $C_{drymatter}$ and $d_1$, $\alpha$, $\beta$, $\gamma$, $\delta$ of the calibration dataset of [1] as well as the target reflectance spectra $R_{target}(\lambda)$ as input. The parameters are calibrated once globally for all leaves by gradient descent. 
- inversion: The inversion mode allows to invert abundances $\alpha$, $\beta$, $\gamma$, $\delta$ by gradient descent using the target reflectance spectra and $C_{water}$, $C_{drymatter}$, $d_1$ of [1] dataset as input. 


$C_{water}$, $C_{drymatter}$ are expressed in $g.cm^{-2}$ and $d_1$ in $\mu m$.

### Data

To run the model and reproduce the results presented in the paper, you must request access to the [1] dataset here: https://lifesciences.datastations.nl/dataset.xhtml?persistentId=doi:10.17026/dans-xs2-44qq 

You will have to store: 

- $C_{water}$, $C_{drymatter}$, $R_{target}$ in a .pt file in the folder data/
- $d_1$ must be measured from the images and stored in a .pt file in the folder data/
- $\alpha$, $\beta$, $\gamma$, $\delta$ must be inverted using the inversion mode of FLIRT and sotred in separated files in the folder data/ 

### Forward 

To run the forward mode: 

```
cd src/
pixi run python main.py --mode forward
```

### Calibration 

To run the calibration mode: 
```
cd src/
pixi run python main.py --mode calibration
```
It will store the calibrated parameters in the folder ```output/```

### Inversion
To run the inversion mode you can run: 
```
cd src/
pixi run python main.py --mode inversion
```

It uses $C_{water}$, $C_{drymatter}$ and $d_1$ as well as target reflectance spectra to invert, by gradient descent, $\alpha$, $\beta$, $\gamma$ and $\delta$.


## Reference

[1] : Buitrago, M.F., Groen, T.A., Skidmore, A.K., Hecker, C.A., 2016. Leaf traits and infrared spectra of 20 plant species. URL: https://doi.org/10.17026/DANS-XS2-44QQ, doi:10.17026/DANS-XS2-44QQ.

## License 

This project is licensed under the GNU Affero General Public License version 3. See LICENSE for the full text.
