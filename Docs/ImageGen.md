# Image and video generation, and the References folder

Status: the image and video engine (stable-diffusion.cpp) with its own web page works as a first version, see section 9. **Not available yet:** the tools the chatbot uses (section 8) and the prompt engine that reads the References files (section 3). The files in References can already be written.

## 1. The idea

You describe your characters, outfits, places and art style once, as text blocks in files. When an image or video is generated, the prompt is built from those blocks, so the same character looks the same every time and you can combine things (character + outfit + scene) without retyping them.

## 2. The folder

```
References/
  AGENTS.md              instructions of the AI (the real file, Config/AGENTS.md links to it)
  Artstyle.md            the art style, block GLOBAL
  Negative.md            the negative prompt, block NEGATIVE
  Characters/
    <Name>/
      <Name>.md          description, outfits, ... of one character
      (images)           reference pictures of the character
  Scenery/
    <Place>/
      <Place>.md         description of one place, world or building
      (images)           reference pictures
```

Rules:
- The folder and its .md file have the same name. That name is how the generator finds the character or place.
- Pictures go into the same folder as the .md file. They are used as reference images (see 6).
- The AI can read all of it but can never change it. It finds the folder through the link `Workspace/References` (installed by llmctl, it points to the real `References/` folder next to the Workspace). The file EverythingHereIsReadOnly.md in the folder tells it so. Only you edit these files.
- The installer writes the default files only when they are missing. It never overwrites yours.
- The shipped example is the character "LisßRosa" with a character file and a scenery file.

## 3. How the files are written (planned prompt engine)

A file is a list of blocks. A block is a name, an equals sign and text:

```
NAME = text of the block
```

A block runs until the next empty line. It may be one very long line, as in the examples.

### Weights
`(some words:1.6)` makes those words stronger (higher number) or weaker (lower number). Normal values are 0.8 to 2.0.
Weights are understood by SD 1.5 and SDXL models, which includes the anime models in the store (Animagine). Other model families (Flux, Wan and so on) may ignore them.

### Inserting other blocks
`[NAME]` is replaced by the block NAME. Several: `[CHAR], [CHAR2]`.
Inside one file `[NAME]` means a block of that same file. From another file you write the file name first: `[LisßRosa.OUTFITS]`.
Blocks may contain other blocks, they are resolved one after another.

### Random choice
`{ first | second | third }` picks one of the alternatives at random, every time a prompt is built. The alternatives may contain commas, weights and `[blocks]`.
Every pair of braces rolls on its own: two `{ }` in one prompt are independent.

### Things that must belong together
Put them into one alternative. Then they are always picked together:

```
LOOKS = { [PROMDRESS], [PROMSCENE] | [SUMMER], [CAFESCENE] }
```

Here the prom dress is only ever combined with the prom scene.

### Checking your names
A name in `[ ]` must exist as a block, with exactly the same spelling. If you rename a block, rename it everywhere it is used.

### The References menu (planned, not built yet)
One button opens the menu. In it there are three kinds of entries, and all three can be created and edited there:

- **Positive prompts:** any number can be switched on or off.
- **Negative prompts:** any number can be switched on or off.
- **References:** these are not switched on. You insert them into your prompt as `[FileName.BlockName]`.

The switched-on prompts are joined in the order shown. Change the order with drag and drop, or with Shift + W A S D / Shift + arrow keys.

All three kinds use the normal formatting described above (blocks, weights, random choice), plus your own files. No path is needed: every file name must be unique in the whole folder tree.

## 4. The default files, one by one

- **Artstyle.md** has the block GLOBAL: quality words, the anime style, anatomy and "one single image" rules. It goes into every prompt.
- **Negative.md** has the block NEGATIVE: everything the picture must not have. It is used for every picture.
- **Characters/LisßRosa/LisßRosa.md**: CHAR and CHAR2 (looks), OUTFITS (two outfits, one is picked at random), RUBBER (the rubber bands) and the helper blocks ALLCHAR and ALLOUTFITS that bundle them.
- **Scenery/LisßRosa/LisßRosa.md**: SCENES, two scenes, one is picked at random.

## 5. Adding your own character or place

1. Create the folder, for example `References/Characters/Mira/`.
2. Create `Mira.md` in it with your blocks (copy the LisßRosa file as a start).
3. Put reference pictures into the same folder.
4. A place works the same way in `References/Scenery/`.
No restart is needed, the files are read when a picture is generated.

## 6. Reference images
In the generator page (section 9) you upload reference images by hand: "Reference Images" for editing models, "Start Frame" for image-to-video (Wan 2.2 TI2V). Taking the pictures from References automatically comes with the prompt engine (planned).

## 7. Models and where they lie
Model store > ImageGen: Animagine XL 4.0 Opt, an anime SDXL model. Model store > VideoGen: Wan 2.2 TI2V 5B (text to video and image to video) with its VAE and text encoder, in two sizes.
The engine sorts files by folder, so they must stay in these places (the store does that, older downloads are moved automatically):

```
Models/ImageGen/checkpoints/        single file image models (SDXL, SD 1.5)
Models/VideoGen/diffusion_models/   video (and big image) models
Models/VideoGen/text_encoders/
Models/VideoGen/vae/
```

Both ImageGen and VideoGen are searched, so a file works from either. LoRAs go into a "loras" folder in either of them.

## 8. Generating in the chat (planned, not available yet)
The AI will get tools for images and videos: use your prompt as it is, improve it (art style, character, negative prompt), write its own, attach reference images, make several at once. Results land in the Workspace. A story or comic mode (several pictures or clips in a row) is planned on top.

## 9. Generating without the chat
1. Installation menu: "stable-diffusion.cpp (image and video generation)". The build takes a while.
2. Model store: download a model (ImageGen or VideoGen).
3. Main menu > "Image / video generator...". llmctl starts llama-swap and shows the address, for example http://127.0.0.1:8080/upstream/image-gen/
4. Open it in the browser, or inside dsh: right sidebar > Browser tab > enter the address. llmctl enables that tab in dsh.
5. On the page: click "Model" below the prompt, choose a recipe (SDXL for Animagine, the Wan 2.2 TI2V recipe for the video model) and the files, then write a prompt and press Generate.

The generator is one more "model" of llama-swap: using it unloads the chat model, chatting again unloads the generator. After 30 minutes without use it is unloaded too.

## 10. Hardware notes
- The engine starts with `--offload-to-cpu --vae-tiling --diffusion-fa`: weights wait in RAM and only what is computing uses VRAM. That suits a card with 6 GB.
- Images: SDXL on a 6 GB card works with these settings but is not fast. Video (Wan 2.2 5B) needs much more time and memory and may fail on 6 GB; try short clips and small sizes first.
- The Vulkan backend of stable-diffusion.cpp has open reports of problems with some video models. If a generation fails, the reason is in Logs/LlamaSwap.log.
