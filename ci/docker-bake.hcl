# TAX-14279: build the engine image and run the tests in it (engine-tests.yml).
variable "SOURCE_COMMIT" {}

target "engine" {
  context    = "."
  dockerfile = "Dockerfile"
  args       = { SOURCE_COMMIT = SOURCE_COMMIT }
}

target "engine-tests" {
  context    = "."
  dockerfile = "ci/engine-tests.Dockerfile"
  contexts   = { engine = "target:engine" }
  # Nothing to keep: the build passing is the test passing.
  output     = ["type=cacheonly"]
}
