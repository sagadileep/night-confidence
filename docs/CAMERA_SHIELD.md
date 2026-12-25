# Camera shield: clear cameras in rain and snow

**Status: design idea by Saga Dileep Sai, 25 December 2026. Not built, not tested.**

![Camera shield](figures/camera_shield.svg)

## Why
In our [night exam](../daylayer/joined/NIGHT_EXAM.md) the system found 14 of 43 people moments in the one drive where wet snow covered both cameras, and 142 of 180 (79 %) in the other snow drives. That is a hint of how much clean glass matters, not a proof: the drives differ in other ways too.

## The idea
A shield in front of the cameras that water does not stay on, and a small wiper that works with it.

1. **Water-repellent surface.** Most drops roll off. It wears off, rain itself wears it down, so it cannot do the job alone.
2. **Small wiper** for what still sticks: wet snow, dirt, insects.
3. **Heating wire at the rim** against ice and snow. Only at the rim: a warm window would show up in the thermal picture.
4. **Hard outer layer**, so that the wiper does not scratch the window.

**The thermal camera needs its own window.** Normal glass blocks heat radiation. Germanium lets it through; it is expensive.

**The wiper blade is no obstacle.** It crosses the picture for a fraction of a second. The hazard memory is made for this: it keeps people in place while a camera cannot see them. A first test with a virtual wiper is linked below.

## What already exists
Wipers, air jets, spinning covers, water-repellent layers and heated windows for car sensors are known, so the parts are not our invention:
- Spinning cover, air and water jet for car cameras: [US 11,140,301](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11140301)
- Wiper for a turning sensor cover: [US 11,535,204](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11535204)
- Thermal camera with heated germanium window and hard layer: [US 2019/0158765](https://uspto.report/patent/app/20190158765)
- Thermal camera built into the windscreen: [Jobert et al. 2024](https://www.arxiv.org/pdf/2410.04928)
- Normal glass blocks thermal radiation: [Teledyne FLIR](https://www.oem.flir.com/learn/discover/a-guide-on-cost-effective-thermal-lens-integration-what-to-know-for-defense-and-autonomous-vehicle-applications/)
- Falling drops wear down strongly water-repellent layers: [Braconnier et al. 2023](https://pubs.rsc.org/en/content/articlepdf/2023/ra/d3ra00700f)

What we would add is the link with the memory, which covers the moment of wiping. We have not searched thoroughly whether this exists.

## First test
A virtual wiper on real night recordings, with the two cameras taking turns: [daylayer/wiper](../daylayer/wiper/README.md).
