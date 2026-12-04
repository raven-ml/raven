A run that stops and resumes from its checkpoint computes the losses of one
that did not stop: its parameters, its windows and its dropout keys are the
same. Twelve windows of 8 tokens make an epoch, so the runs cross into a second.

  $ ../tiny.exe
  $ train () {
  >   ../../train.exe --device CPU --tokens tokens.npy --model model.safetensors \
  >     --config config.json --batch-size 4 --seq-len 8 --dropout 0.1 "$@" \
  >     | grep '^step'
  > }
  $ train --steps 6 > whole
  $ train --steps 4 --checkpoint ck.safetensors > first
  $ train --steps 2 --checkpoint ck.safetensors > rest
  $ cat first rest | diff whole -
  $ sed 's/loss .*/loss/' rest
  step    5  loss
  step    6  loss
