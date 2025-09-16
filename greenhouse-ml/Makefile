IMAGE=greenhouse-train:2.15

.PHONY: docker-build docker-train docker-synth docker-export synth

docker-build:
	docker build -f Dockerfile.train -t $(IMAGE) .

docker-train:
	docker run --rm -v $$(pwd)/data:/app/data -v $$(pwd)/models:/app/models $(IMAGE)

docker-synth:
	docker run --rm -v $$(pwd)/data:/app/data $(IMAGE) bash -lc "python scripts/generate_synth.py --rows 4000 --out data/greenhouse_data.csv"

docker-export:
	docker run --rm -v $$(pwd)/models:/app/models -v $$(pwd)/export:/app/export $(IMAGE) bash -lc "python scripts/tflite_to_header.py models/model_quant.tflite export/model_data.h --symbol g_model --namespace greenhouse"

synth:
	python3 scripts/generate_synth.py --rows 4000 --out data/greenhouse_data.csv

