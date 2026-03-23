import os
from options.test_options import TestOptions
from data import create_dataset
from models import create_model
from util.visualizer import save_images
from util import html


def main():
    opt = TestOptions().parse()

    # Hardcode important test settings
    opt.num_threads = 0   # test code only supports num_threads = 0
    opt.batch_size = 1    # test code only supports batch_size = 1
    opt.serial_batches = True  # no shuffle
    opt.no_flip = True
    opt.display_id = -1

    dataset = create_dataset(opt)
    model = create_model(opt)
    model.setup(opt)

    # create website
    web_dir = os.path.join(opt.results_dir, opt.name,
                           f"{opt.phase}_{opt.epoch}")
    webpage = html.HTML(web_dir,
                        f"Experiment = {opt.name}, Phase = {opt.phase}, Epoch = {opt.epoch}")

    print(f"Creating web directory at: {web_dir}")

    for i, data in enumerate(dataset):
        if i >= opt.num_test:
            break

        model.set_input(data)
        model.test()
        visuals = model.get_current_visuals()
        img_path = model.get_image_paths()

        if i % 5 == 0:
            print(f"Processing ({i})... {img_path}")

        save_images(webpage, visuals, img_path,
                    aspect_ratio=opt.aspect_ratio,
                    width=opt.display_winsize)

    webpage.save()
    print("Testing complete. Results saved.")


if __name__ == '__main__':
    main()
