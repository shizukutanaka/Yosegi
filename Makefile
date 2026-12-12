build:
	go build -trimpath -ldflags "-s -w" -o bin/yosegi ./cmd/yosegi

test:
	go test ./...

.PHONY: build test
