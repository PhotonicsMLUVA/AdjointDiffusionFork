cd ~/AdjointDiffusion/datasets/64
for k in 2 5 8; do
  for f in sigma$k/struct/*.png; do
    mv "$f" "sigma$k/struct/sigma${k}_$(basename "$f")"
  done
done
