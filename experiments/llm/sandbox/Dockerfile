# E1 execution image: the pyCSAMT fixture image built from git-tracked files at
# the frozen commit (packaging/agent-fixture/build.sh, tag 87675587), plus
# pyproj. At that commit pyproj sat only in the optional "geo" extra although
# pycsamt.site imports pycsamt.gis, so a clean install could not read EDI files
# (fixed in pyproject.toml after the commit). Nothing else is added.
FROM pycsamt-agent-fixture:87675587
USER root
RUN pip install "pyproj>=3.3" \
    && python -c "import pycsamt.site, pyproj; print('pyproj', pyproj.__version__)"
USER 65534:65534
