#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int kClasses = 10;
constexpr int kRows = 28;
constexpr int kCols = 28;
constexpr int kFeatures = kRows * kCols;
using Image = std::array<double, kFeatures>;
struct Dataset { std::vector<Image> images; std::vector<int> labels; };

uint32_t read_be_u32(std::istream& in) {
    unsigned char b[4];
    if (!in.read(reinterpret_cast<char*>(b), 4)) throw std::runtime_error("Unexpected end of IDX file");
    return (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) | (uint32_t(b[2]) << 8) | uint32_t(b[3]);
}
Dataset load_mnist(const std::string& image_path, const std::string& label_path) {
    std::ifstream image_file(image_path, std::ios::binary), label_file(label_path, std::ios::binary);
    if (!image_file) throw std::runtime_error("Cannot open " + image_path + ". Did you unzip MNIST?");
    if (!label_file) throw std::runtime_error("Cannot open " + label_path + ". Did you unzip MNIST?");
    const uint32_t image_magic = read_be_u32(image_file);
    const uint32_t image_count = read_be_u32(image_file);
    const uint32_t rows = read_be_u32(image_file);
    const uint32_t cols = read_be_u32(image_file);
    const uint32_t label_magic = read_be_u32(label_file);
    const uint32_t label_count = read_be_u32(label_file);
    if (image_magic != 2051 || label_magic != 2049) throw std::runtime_error("Invalid MNIST IDX magic number");
    if (rows != kRows || cols != kCols || image_count != label_count) throw std::runtime_error("Unexpected MNIST dimensions/count");
    Dataset data;
    data.images.resize(image_count);
    data.labels.resize(label_count);
    for (uint32_t n = 0; n < image_count; ++n) {
        for (int p = 0; p < kFeatures; ++p) {
            unsigned char pixel;
            if (!image_file.read(reinterpret_cast<char*>(&pixel), 1)) throw std::runtime_error("Truncated image file");
            data.images[n][p] = pixel / 255.0; // scale input pixels to [0, 1]
        }
        unsigned char label;
        if (!label_file.read(reinterpret_cast<char*>(&label), 1)) throw std::runtime_error("Truncated label file");
        if (label >= kClasses) throw std::runtime_error("MNIST label outside 0..9");
        data.labels[n] = label;
    }
    return data;
}

class SoftmaxClassifier {
public:
    // Each class has 784 pixel weights and one bias. Start at zero.
    std::array<std::array<double, kFeatures>, kClasses> weights{};
    std::array<double, kClasses> bias{};

    std::array<double, kClasses> probabilities(const Image& x) const {
        std::array<double, kClasses> scores{};
        double max_score = -1e100;
        for (int c = 0; c < kClasses; ++c) {
            double z = bias[c];
            for (int j = 0; j < kFeatures; ++j) z += weights[c][j] * x[j];
            scores[c] = z;
            max_score = std::max(max_score, z);
        }
        double sum = 0.0;
        for (double& z : scores) { z = std::exp(z - max_score); sum += z; }
        for (double& p : scores) p /= sum;
        return scores;
    }

    int predict(const Image& x) const {
        const auto p = probabilities(x);
        return static_cast<int>(std::max_element(p.begin(), p.end()) - p.begin());
    }

    void train_batch(const Dataset& data, const std::vector<size_t>& order,
                     size_t begin, size_t end, double learning_rate) {
        std::array<std::array<double, kFeatures>, kClasses> grad_w{};
        std::array<double, kClasses> grad_b{};
        const double batch_size = static_cast<double>(end - begin);
        for (size_t q = begin; q < end; ++q) {
            const size_t n = order[q];
            const auto p = probabilities(data.images[n]);
            for (int c = 0; c < kClasses; ++c) {
                const double error = p[c] - (data.labels[n] == c ? 1.0 : 0.0);
                grad_b[c] += error;
                for (int j = 0; j < kFeatures; ++j) grad_w[c][j] += error * data.images[n][j];
            }
        }
        // Average gradients over this mini-batch, then take one gradient-descent step.
        for (int c = 0; c < kClasses; ++c) {
            bias[c] -= learning_rate * grad_b[c] / batch_size;
            for (int j = 0; j < kFeatures; ++j) weights[c][j] -= learning_rate * grad_w[c][j] / batch_size;
        }
    }
};

double accuracy(const SoftmaxClassifier& model, const Dataset& data, size_t start, size_t count) {
    size_t correct = 0;
    for (size_t i = start; i < start + count; ++i) correct += (model.predict(data.images[i]) == data.labels[i]);
    return static_cast<double>(correct) / count;
}

double cross_entropy(const SoftmaxClassifier& model, const Dataset& data, size_t start, size_t count) {
    double total = 0.0;
    for (size_t i = start; i < start + count; ++i) {
        const auto p = model.probabilities(data.images[i]);
        total -= std::log(std::max(p[data.labels[i]], 1e-15));
    }
    return total / count;
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string dir = argc > 1 ? argv[1] : "data";
        const int epochs = argc > 2 ? std::stoi(argv[2]) : 10;
        const size_t batch_size = argc > 3 ? std::stoul(argv[3]) : 128;
        const double learning_rate = argc > 4 ? std::stod(argv[4]) : 0.1;
        if (epochs < 1 || batch_size < 1 || learning_rate <= 0.0) throw std::runtime_error("epochs, batch size and learning rate must be positive");

        std::cout << "Loading MNIST IDX files from: " << dir << "\n";
        Dataset train = load_mnist(dir + "/train-images-idx3-ubyte", dir + "/train-labels-idx1-ubyte");
        Dataset test = load_mnist(dir + "/t10k-images-idx3-ubyte", dir + "/t10k-labels-idx1-ubyte");
        if (train.images.size() < 1000) throw std::runtime_error("Training set is too small");
        // Keep 5,000 training examples aside for development; do not train on them.
        const size_t dev_count = 5000;
        const size_t train_count = train.images.size() - dev_count;
        std::vector<size_t> order(train_count);
        std::iota(order.begin(), order.end(), 0);
        SoftmaxClassifier model;
        std::mt19937 rng(2026); // fixed seed makes the demonstration reproducible
        std::cout << "Training examples: " << train_count << ", dev examples: " << dev_count
                  << ", test examples: " << test.images.size() << "\n";
        std::cout << "Mini-batch=" << batch_size << ", learning rate=" << learning_rate << "\n\n";
        for (int epoch = 1; epoch <= epochs; ++epoch) {
            std::shuffle(order.begin(), order.end(), rng);
            for (size_t start = 0; start < train_count; start += batch_size) {
                const size_t end = std::min(start + batch_size, train_count);
                model.train_batch(train, order, start, end, learning_rate);
            }
            std::cout << "Epoch " << std::setw(2) << epoch
                      << " | dev accuracy: " << std::fixed << std::setprecision(4) << accuracy(model, train, train_count, dev_count)
                      << " | dev cross-entropy: " << std::setprecision(4) << cross_entropy(model, train, train_count, dev_count) << "\n";
        }
        // Use the official test set only for the final report.
        std::cout << "\nFinal test accuracy: " << std::fixed << std::setprecision(4) << accuracy(model, test, 0, test.images.size())
                  << "\nFinal test cross-entropy: " << std::setprecision(4) << cross_entropy(model, test, 0, test.images.size()) << "\n";
        std::cout << "\nSample predictions (first 12 test images):\n";
        for (int i = 0; i < 12; ++i) {
            const auto probs = model.probabilities(test.images[i]);
            std::cout << "image " << std::setw(2) << i << ": true=" << test.labels[i]
                      << ", predicted=" << model.predict(test.images[i]) << ", confidence="
                      << std::setprecision(3) << *std::max_element(probs.begin(), probs.end()) << "\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}



