
# Mika - A Genshin Impact map extractor

<p align="center"> <img src="https://github.com/user-attachments/assets/debc059f-08c0-443b-86dc-3f9dc5f955a7" alt="Alt text" width="400"> </p>

#### Genshin impact has a large map of all the regions in the game, yet the only place people can find a high resolution map outside of the game is through the Appsample interactive map. This repo contains scripts that download the entire map at the highest resolution provided by appsample, then provides an optional upscaler using Waifu-2x


## To run:
Replace the title url with any tile from the network requests tab of the interactive map. Usually though, the only part that changes is the patch version (v**xx**-rc1), where **xx** is currently v72 for Patch 7.2.  Future updates will likely use the same format. (v73,v74, etc.)
Note that versions without map changes will not get dedicated urls.

    python .\gidownloader2.py --output teyvat_latest.png --tile-url https://game-cdn.appsample.com/gim/map-teyvat/v72-rc1/11/tile-1_1.jpg

Since some parts of the map are low resolution, an artistic upscaler can be used, and is included here. It uses settings designed for art, and usually sharpens lines at the cost of ~100mb more in the final image.
To upscale, just pass the exe as a flag to upscaleng.py

    python .\upscaleng.py --waifu2x-exe .\waifu2x-ncnn-vulkan-20250915-windows\waifu2x-ncnn-vulkan.exe
