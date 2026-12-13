# Image Enhancement and Restoration · Speaker notes

## 01   Opening

Hello everyone. We are Group Ten from Reading Academy. Today we will show how we processed two images using traditional image processing methods.

## 02   Two tasks

Li Zhuowen and Zhang Yuehan worked on the handwriting. Yu Minran and Zhang Taocheng worked on the flower image. Let’s start with the handwritten page.

## 03   Why the corners turn black

Look at the top left corner. The paper is much darker here than in the centre. When we use one threshold on the whole scan, much of the paper turns black. We assume that the light changes slowly across the page. So we first find paper, then correct the light, and finally separate the ink.

## 04   Finding paper

We divide the scan into seven rows and seven columns. In each tile, we use the eightieth percentile as a local paper level, Q. We measure how dark each pixel is compared with Q. Otsu finds the split that best separates two groups. The white pixels on the right are our paper samples.

## 05   Estimating the light

If we blur the entire page, thick writing makes the background look too dark. Instead, we average only the paper samples. The bottom part of the fraction gives the total weight of nearby paper. Dividing by it keeps our estimate fair, even near thick strokes. Notice how the letters disappear from the light map.

## 06   Correcting shadows

We want the paper level to be about two hundred and thirty. We divide this target by the local background to get a gain. Dark corners get a larger gain. Adding a fixed offset in each region would also brighten black ink. With multiplication, a black pixel stays black.

## 07   Repairing strokes

These crops show the same letters. First, a small Gaussian filter smooths the edges. Then we invert the image so the ink is bright. We expand the strokes and shrink them back with a cross-shaped filter. This can close small breaks. But a real gap can also get narrower. We then invert the image back.

## 08   Separating ink

Next, we stretch the grey levels so that two hundred and thirty becomes white. We run Otsu again, this time on the enhanced image. Pixels at or below one hundred and forty-two become black. The first threshold helped us measure the paper. This one gives us the final ink.

## 09   What changed?

We compared all three outputs with the same reference. Without closing, we got the best F1 score and the lowest distortion. Closing recovered sixty-three more points along the centres of the strokes. But it also marked more paper as ink. So we kept closing for stroke coverage. For overall accuracy, we would skip it. Now let’s move to the flower image.

## 10–12   Flower image

[Slides 10–12 are reserved for Yu Minran and Zhang Taocheng. Allow 2–3 minutes.]

## 13   Closing

Thank you for listening. We’re happy to take your questions.
