# FDDB evaluator mirror pinned in README. OpenCV 3 retains the legacy C API.
FROM ubuntu:18.04@sha256:152dc042452c496007f07ca9127571cb9c29697f42acbfad72324b2bb2e43c98
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends g++ libopencv-dev pkg-config make ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /src
LABEL fddb.source="https://github.com/imistyrain/fddb" fddb.revision="7051c776b21da2aaf0d6b9e96407dc651e5006a8"
COPY evaluation/ ./
# The mirror added an unused local header which is not distributed with it.
# Remove only that include; region overlap and Hungarian matching are unchanged.
RUN sed -i '/#include "mropencv.h"/d' evaluate.cpp
RUN g++ -O2 -std=c++11 $(pkg-config --cflags opencv) EllipseR.cpp EllipsesSingleImage.cpp Hungarian.cpp MatchPair.cpp Matching.cpp OpenCVUtils.cpp RectangleR.cpp RectanglesSingleImage.cpp Region.cpp RegionsSingleImage.cpp Results.cpp evaluate.cpp -o /usr/local/bin/fddb-evaluate $(pkg-config --libs opencv)
ENTRYPOINT ["/usr/local/bin/fddb-evaluate"]
